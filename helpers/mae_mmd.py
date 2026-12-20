"""Class-wise MMD regularizer in Drifting's latent-MAE feature space (--mmd_coef > 0).

Each step, the world is split into groups of --mmd_gpus_per_class GPUs and each group takes one class (the same
class on every GPU of the group), so every step covers world_size / mmd_gpus_per_class classes. Each GPU of a group
generates mmd_n_gen / mmd_gpus_per_class fresh samples of that class with gradients (they ride along in the normal
generator forward, so DDP still sees one forward / backward) and takes mmd_n_real / mmd_gpus_per_class of the class's
real images, a disjoint share per GPU.

Features: the 85 sets of MAEResNet.get_activations with the drift-loss settings (the same sets as the paired MAE
loss): 12 feature maps x {map, mean, std, 2x2 / 4x4 patch means and stds} + norm_x, each a (B, T, D) set of
per-position tokens. Before the kernel, each set is centred on its mean real feature and divided by a fixed scale:
the median distance between two real images of the same class at the same position (both measured once at startup
on 32 classes x 64 images, pooled over classes and positions). The kernel is a sum of RBFs, one per
--mmd_bandwidths entry b, k(x, y) = sum_b exp(-|x - y|^2 / (2 b^2)), applied per set and per position
(--mmd_bandwidths 1.0: the single sigma = 1 RBF).

Loss: the unbiased MMD^2 estimate per set and per position,
    MMD^2 = mean_{i != j} k(g_i, g_j) + mean_{r != r'} k(r, r') - 2 mean_{i, r} k(g_i, r),
averaged over positions and over the 85 sets with equal weight, and over the classes of the step. The generated
samples of a class are spread over the GPUs of its group: each GPU keeps gradients through its own samples and
sees the others' (all-gathered within the group, in bf16) as fixed, with the factor 2 that makes the gen-gen
gradient exact. The gen-real term uses each GPU's own share of real images (unbiased, no real features are
exchanged). The real-real term has no gradient (fixed features and widths); it is only part of the logged value.

Speed: sets of the same (positions, dims) shape are stacked and processed as one batch (~16 groups instead of 85
sets), the group math is torch.compile'd with --compile, and the feature exchange runs while the real images go
through the MAE.
"""
import math
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch import autocast

ACT_KWARGS = dict(patch_mean_size=[2, 4], patch_std_size=[2, 4], use_std=True, use_mean=True, every_k_block=2)
# --mmd_sets: which MAE feature sets MMD uses. Stage 1 = conv1 + layer1 (32x32 grid, local texture), stage 2 = layer2
# (16x16); each with all its summaries (map, mean, std, 2x2 / 4x4 patch means and stds).
SET_FILTERS = {'all': lambda k: True,
               'stage1': lambda k: k.startswith(('conv1', 'layer1')),
               'stage12': lambda k: k.startswith(('conv1', 'layer1', 'layer2'))}
# --mmd_drop_fine_std: the std summaries (whole-map std and 2x2 / 4x4 patch stds) of the stage-1-2 maps, i.e. the sets
# that measure the amount of fine texture per image. Dropped from both the class-wise and the global MMD.
FINE_STD_MAPS = ('conv1', 'layer1', 'layer1_blk2', 'layer2', 'layer2_blk2', 'layer2_blk4')
FINE_STD_KEYS = frozenset(f'{m}_std{sfx}' for m in FINE_STD_MAPS for sfx in ('', '_2', '_4'))


def keep_set(H, k):
    return not (getattr(H, 'mmd_drop_fine_std', False) and k in FINE_STD_KEYS)


@contextmanager
def fp32_matmul():
    """True fp32 matmuls (no TF32) inside: squared distances by expansion lose precision otherwise."""
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)


def sqdist(a, b):
    """(K, n, D) x (K, m, D) float32 -> (K, n, m) squared distances (no sqrt: finite gradient at 0)."""
    return (a.pow(2).sum(-1, keepdim=True) + b.pow(2).sum(-1).unsqueeze(1)
            - 2.0 * torch.bmm(a, b.transpose(1, 2))).clamp_min(0.0)


def _flat(x, centre, scale):
    """(S, m, T, D) features of S same-shaped sets -> centred, scaled fp32 (S*T, m, D): one batch per set and position."""
    S, m, T, D = x.shape
    x = (x.float() - centre.unsqueeze(1)) / scale.view(S, 1, 1, 1)
    return x.permute(0, 2, 1, 3).reshape(S * T, m, D)


def group_terms(g_loc, g_all_cs, real, centre, scale, self_cols, bws):
    """Kernel terms of one group of S same-shaped sets, fp32.

    g_loc (S, n, T, D) this GPU's generated features (with grad); g_all_cs (S, N, T, D) all generated features of the
    class, already centred and scaled (detached; this GPU's own rows at self_cols); real (S, R, T, D); centre
    (S, T, D) and scale (S,) per set; bws: kernel widths.
    Returns gg (S, B): per set and width, the sum over i in g_loc, j != i in g_all of k_b(g_i, g_j), averaged over
    positions; gr (S, B): the mean over (i, r) of k_b(g_i, r), averaged over positions."""
    S, n, T, _ = g_loc.shape
    N = g_all_cs.shape[1]
    a = _flat(g_loc, centre, scale)                                         # (S*T, n, D)
    A = g_all_cs.float().permute(0, 2, 1, 3).reshape(S * T, N, -1)          # (S*T, N, D)
    r = _flat(real, centre, scale)                                          # (S*T, R, D)
    d_gg, d_gr = sqdist(a, A), sqdist(a, r)
    not_self = torch.ones(n, N, device=a.device, dtype=a.dtype)
    not_self[torch.arange(n, device=a.device), self_cols] = 0.0
    gg, gr = [], []
    for b in bws:
        c = -0.5 / (b * b)
        gg.append((torch.exp(c * d_gg) * not_self).sum(dim=(1, 2)).view(S, T).mean(1))
        gr.append(torch.exp(c * d_gr).mean(dim=(1, 2)).view(S, T).mean(1))
    return torch.stack(gg, 1), torch.stack(gr, 1)


@torch.no_grad()
def group_rr(real, centre, scale, bws):
    """(S, B): per set and width, the mean over r != r' of k_b(r, r'), averaged over positions."""
    S, R, T, _ = real.shape
    r = _flat(real, centre, scale)
    d = sqdist(r, r)
    off = 1.0 - torch.eye(R, device=r.device, dtype=r.dtype)
    return torch.stack([(torch.exp(-0.5 / (b * b) * d) * off).sum(dim=(1, 2)).view(S, T).mean(1) / (R * (R - 1))
                        for b in bws], 1)


class MAEMMD:
    def __init__(self, H, mae, real_table, class_ranges, device, logprint=None):
        self.H = H
        self.mae = mae                                        # frozen MAEResNet, shared with the paired MAE loss
        self.real_table = real_table                          # (N_data, C*S*S) real latents on the GPU, class-sorted
        self.class_ranges = class_ranges                      # class -> (start, end) rows of real_table
        self.device = device
        self.coef = float(H.mmd_coef)
        self.bws = tuple(float(b) for b in str(getattr(H, 'mmd_bandwidths', '1.0')).split(','))
        self.sets = str(getattr(H, 'mmd_sets', 'all'))
        self.s12_weight = float(getattr(H, 'mmd_stage12_weight', 1.0))
        self.W = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.G = int(H.mmd_gpus_per_class)
        if self.W % self.G:
            raise ValueError(f'--mmd_gpus_per_class {self.G} must divide the number of GPUs ({self.W}).')
        if H.mmd_n_gen % self.G or H.mmd_n_real % self.G:
            raise ValueError('--mmd_n_gen and --mmd_n_real must be multiples of --mmd_gpus_per_class.')
        if min(self.bws) <= 0:
            raise ValueError('--mmd_bandwidths must all be > 0.')
        self.n_classes_step = self.W // self.G
        self.group, self.pos = divmod(self.rank, self.G)      # which class of the step, which share within it
        self.n_loc = H.mmd_n_gen // self.G
        self.r_loc = H.mmd_n_real // self.G
        if H.mmd_n_gen < 2 or self.r_loc < 2:
            raise ValueError('--mmd_n_gen must be >= 2 and --mmd_n_real / --mmd_gpus_per_class >= 2.')
        self.classes = sorted(c for c, (s, e) in class_ranges.items() if e - s >= self.r_loc)
        self.pg = None
        if self.G > 1:                                        # every rank creates every group, in the same order
            for g in range(self.n_classes_step):
                pg = dist.new_group(list(range(g * self.G, (g + 1) * self.G)))
                if g == self.group:
                    self.pg = pg
        compile_ = getattr(H, 'compile', False)
        if compile_:   # group_terms sees ~16 different set shapes
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        self.feat = torch.compile(self._features) if compile_ else self._features
        self.terms = torch.compile(group_terms) if compile_ else group_terms
        self.zgen = torch.Generator(device=device).manual_seed(int(H.seed) + 104729 * (self.rank + 1))
        self.comm_dtype = torch.bfloat16                      # generated features are shared in bf16 (centred, scaled)
        self._epoch, self._order = None, None
        self._compute_scales(logprint)
        self._self_cols = torch.arange(self.n_loc, device=device) + self.pos * self.n_loc

    def _features(self, x):
        return self.mae.get_activations(x, **ACT_KWARGS)

    def _latents(self, rows):
        H = self.H
        return self.real_table.index_select(0, rows).view(len(rows), H.image_channels, H.latent_spatial_size,
                                                          H.latent_spatial_size)

    def _setup(self, keys, scales, centres, weights=None):
        """keys: the feature sets; scales (n_sets,); centres: key -> (T, D); weights (n_sets,) per-set loss weights
        (default: --mmd_stage12_weight on the stage-1-2 sets, 1 elsewhere). Groups same-shaped sets."""
        self.keys, self.scales, self.centres = list(keys), scales, centres
        if weights is None:
            s12 = SET_FILTERS['stage12']
            weights = [self.s12_weight if s12(k) else 1.0 for k in self.keys]
        self.set_w = torch.as_tensor(weights, dtype=torch.float32, device=scales.device)
        by_shape = {}
        for i, k in enumerate(self.keys):
            by_shape.setdefault(tuple(centres[k].shape), []).append(i)
        self.groups = [(idx, torch.stack([centres[self.keys[i]] for i in idx]), scales[idx])
                       for idx in by_shape.values()]          # (set indices, centres (S, T, D), scales (S,))

    @torch.no_grad()
    def _compute_scales(self, logprint, n_cls=32, n_per=64, keep=100_000):
        """Per set: median distance between two real images of the same class at the same position (the scale), and
        the mean real feature (the centre). Both are broadcast from rank 0, so every GPU uses identical values."""
        g = torch.Generator().manual_seed(1234)
        cls = [self.classes[i] for i in torch.randperm(len(self.classes), generator=g)[:n_cls].tolist()]
        vals, sums, count = {}, {}, 0
        for c in cls:
            s, e = self.class_ranges[c]
            rows = (s + torch.randperm(e - s, generator=g)[:n_per]).to(self.device)
            with autocast(device_type='cuda', dtype=self.H.amp_dtype_torch):
                f = self.feat(self._latents(rows))
            m = len(rows)
            count += m
            iu = torch.triu_indices(m, m, 1, device=self.device)
            for k, v in f.items():
                v = v.float()
                sums[k] = sums.get(k, 0.0) + v.sum(0)
                v = (v - v.mean(0)).transpose(0, 1)           # (T, m, D)
                with fp32_matmul():
                    d = sqdist(v, v)[:, iu[0], iu[1]].sqrt().flatten()
                if d.numel() > keep:
                    d = d[torch.randint(d.numel(), (keep,), device=d.device, generator=None)]
                vals.setdefault(k, []).append(d)
        if getattr(self.H, 'mmd_drop_fine_std', False) and not FINE_STD_KEYS <= set(vals):
            raise ValueError(f'--mmd_drop_fine_std: sets not produced by the MAE: {sorted(FINE_STD_KEYS - set(vals))}')
        keys = [k for k in sorted(vals) if SET_FILTERS[self.sets](k) and keep_set(self.H, k)]
        scales = torch.stack([torch.cat(vals[k]).median() for k in keys]).clamp_min(1e-6)
        shapes = [sums[k].shape for k in keys]
        centres = torch.cat([(sums[k] / count).flatten() for k in keys])
        if dist.is_initialized():                             # identical on every rank
            dist.broadcast(scales, src=0)
            dist.broadcast(centres, src=0)
        self._setup(keys, scales, {k: c.view(s) for k, c, s in
                                   zip(keys, centres.split([math.prod(s) for s in shapes]), shapes)})
        if logprint is not None and self.rank == 0:
            logprint(f'[mmd] {len(self.keys)} feature sets ({self.sets}, stage-1-2 weight {self.s12_weight:g}) in {len(self.groups)} shape groups, scales min/median/max '
                     f'{scales.min().item():.4g}/{scales.median().item():.4g}/{scales.max().item():.4g}; '
                     f'{self.n_classes_step} classes per step, {self.H.mmd_n_gen} generated + '
                     f'{self.H.mmd_n_real} real per class, kernel widths {self.bws}, coef {self.coef}')

    def step_inputs(self, epoch, step):
        """Noise, labels and real latents of this GPU's MMD share at (epoch, step). The class and the real-image
        split are the same on every GPU of a group; the noise differs per GPU."""
        if self._epoch != epoch:
            g = torch.Generator().manual_seed(int(self.H.seed) * 1000003 + epoch)
            self._order = [self.classes[i] for i in torch.randperm(len(self.classes), generator=g).tolist()]
            self._epoch = epoch
        c = self._order[(step * self.n_classes_step + self.group) % len(self._order)]
        s, e = self.class_ranges[c]
        g = torch.Generator().manual_seed(int(self.H.seed) * 7919 + epoch * 1000003 + step * 1009 + c)
        n_real = min(self.H.mmd_n_real, e - s) // self.G * self.G
        rows = s + torch.randperm(e - s, generator=g)[:n_real]
        share = n_real // self.G
        rows = rows[self.pos * share:(self.pos + 1) * share].to(self.device)
        z = torch.randn(self.n_loc, self.H.latent_dim, device=self.device, generator=self.zgen)
        y = torch.full((self.n_loc,), c, dtype=torch.long, device=self.device)
        return z, y, self._latents(rows)

    def _stack(self, f, idx):
        return torch.stack([f[self.keys[i]] for i in idx])    # (S, m, T, D)

    def loss(self, gen, real):
        """gen (n_loc, C, S, S): this GPU's MMD samples, with gradients; real (r_loc, C, S, S).
        Returns (loss, stats): loss is already multiplied by mmd_gpus_per_class, so after DDP averages the gradients
        over all GPUs it is the gradient of the mean over the step's classes of MMD^2; stats (1 + 2B, n_sets),
        detached: this GPU's share of each set's MMD^2 value, then per width its mean gen-real kernel, then per width
        its mean gen-gen kernel."""
        N, n, G, B = self.G * self.n_loc, self.n_loc, self.G, len(self.bws)
        with autocast(device_type='cuda', dtype=self.H.amp_dtype_torch):
            f_gen = self.feat(gen)
        # this GPU's generated features, centred and scaled, packed per sample and shared within the class group
        # while the real images go through the MAE
        with torch.no_grad(), autocast(device_type='cuda', enabled=False):
            cs = [((self._stack(f_gen, idx).detach().float() - ce.unsqueeze(1)) / sc.view(-1, 1, 1, 1))
                  .to(self.comm_dtype) for idx, ce, sc in self.groups]                  # (S, n, T, D) per group
            flat = torch.cat([c.permute(1, 0, 2, 3).reshape(n, -1) for c in cs], dim=1).contiguous()
            work = None
            if G > 1:
                out = torch.empty((N, flat.shape[1]), dtype=flat.dtype, device=flat.device)
                work = dist.all_gather_into_tensor(out, flat, group=self.pg, async_op=True)
            else:
                out = flat
        with torch.no_grad(), autocast(device_type='cuda', dtype=self.H.amp_dtype_torch):
            f_real = self.feat(real)
        if work is not None:
            work.wait()
        cs_all = [p.reshape(N, *c.shape[0:1], *c.shape[2:]).permute(1, 0, 2, 3)
                  for p, c in zip(out.split([c.numel() // n for c in cs], dim=1), cs)]   # (S, N, T, D) per group
        stats = torch.zeros(1 + 2 * B, len(self.keys), device=self.device)
        total = 0.0
        with autocast(device_type='cuda', enabled=False), fp32_matmul():
            for (idx, ce, sc), c_all in zip(self.groups, cs_all):
                g_loc, r = self._stack(f_gen, idx), self._stack(f_real, idx)
                gg, gr = self.terms(g_loc, c_all, r, ce, sc, self._self_cols, self.bws)   # (S, B) each
                rr = group_rr(r, ce, sc, self.bws)
                # gradient surrogate: x2 on the gen-gen term because the partner of each pair is held fixed;
                # sets enter with their weight (weighted mean over sets)
                ix = torch.as_tensor(idx, device=self.device)
                total = total + (self.set_w[ix, None] * (2.0 * gg / (N * (N - 1)) - 2.0 * gr / G)).sum()
                stats[0, ix] = (gg.detach() / (N * (N - 1)) + rr / G - 2.0 * gr.detach() / G).sum(1)
                stats[1:1 + B, ix] = gr.detach().T
                stats[1 + B:, ix] = (gg.detach() / (n * (N - 1))).T
        return G * total / self.set_w.sum(), stats

    def epoch_metrics(self, stats_sum, n_steps):
        """stats_sum: (1 + 2B, n_sets) sum over this GPU's steps of loss()'s stats. Collective: call on every rank."""
        s = stats_sum.clone()
        if dist.is_initialized():
            dist.all_reduce(s, op=dist.ReduceOp.SUM)
        n_steps = max(n_steps, 1)
        B = len(self.bws)
        per_set = s[0] / (self.n_classes_step * n_steps)      # MMD^2 per set, mean over classes and steps
        w = self.set_w.to(per_set.dtype)
        out = {'mmd': ((w * per_set).sum() / w.sum()).item(),   # weighted as in the loss
               'mmd_unweighted': per_set.mean().item(), 'mmd_set_max': per_set.max().item()}
        for j, b in enumerate(self.bws):
            sfx = '' if j == 0 else f'_w{b:g}'
            k_real = s[1 + j] / (self.W * n_steps)
            k_gen = s[1 + B + j] / (self.W * n_steps)
            out.update({f'mmd_k_real_min{sfx}': k_real.min().item(), f'mmd_k_real_med{sfx}': k_real.median().item(),
                        f'mmd_k_real_max{sfx}': k_real.max().item(), f'mmd_k_gen_med{sfx}': k_gen.median().item()})
        return out


def image_level(k, v):
    """Sets with one token per image (each map's overall mean and std, norm_x), without the 4x4-patch stats of the 4x4
    stage-4 maps (a 4x4 patch there is the whole map: duplicates of their mean / std)."""
    return v.shape[1] == 1 and not k.endswith(('_mean_4', '_std_4'))


class MAEGlobalMMD:
    """Global MMD regularizer (--mmd_global_coef > 0): unbiased MMD^2 between generated and real images pooled over all
    classes, on the MAE's image-level features (25 sets for 32x32 latents).

    Each step every GPU generates --mmd_global_n_gen fresh samples with random labels (with gradients, in the same
    generator forward as the IMLE pairs) and takes --mmd_global_n_real random training images of any class. Each set is
    centred on its mean real feature and divided by the median distance between real images of random classes (both
    fixed at startup, identical on every GPU); RBF with sigma = 1; equal-weight mean over sets. The (small) image-level
    features of all GPUs are all-gathered; each GPU keeps gradients through its own samples, with the factor 2 for the
    gen-gen pairs whose partner is held fixed, and its loss is multiplied by world_size so that the DDP average is the
    gradient of the global MMD^2."""

    def __init__(self, H, mae, real_table, class_ranges, device, logprint=None, feat=None, n_cal=512):
        self.H, self.mae, self.real_table, self.device = H, mae, real_table, device
        self.coef = float(H.mmd_global_coef)
        self.W = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.n_gen, self.n_real = int(H.mmd_global_n_gen), int(H.mmd_global_n_real)
        if self.W * self.n_gen < 2 or self.W * self.n_real < 2:
            raise ValueError('--mmd_global_n_gen and --mmd_global_n_real must give >= 2 samples over all GPUs.')
        self.classes = torch.tensor(sorted(c for c, (s, e) in class_ranges.items() if e > s), device=device)
        self.feat = feat if feat is not None else (
            torch.compile(self._features) if getattr(H, 'compile', False) else self._features)
        self.zgen = torch.Generator(device=device).manual_seed(int(H.seed) + 15485863 * (self.rank + 1))
        self.cgen = torch.Generator(device=device).manual_seed(int(H.seed) * 31 + 7 + self.rank)
        self._calibrate(n_cal, logprint)
        self._self_cols = torch.arange(self.n_gen, device=device) + self.rank * self.n_gen

    def _features(self, x):
        return self.mae.get_activations(x, **ACT_KWARGS)

    def _latents(self, rows):
        H = self.H
        return self.real_table.index_select(0, rows).view(len(rows), H.image_channels, H.latent_spatial_size,
                                                          H.latent_spatial_size)

    def _setup(self, keys, centres, scales):
        """keys: the image-level sets; centres: key -> (D,); scales (n_sets,)."""
        self.keys, self.centres, self.scales = list(keys), centres, scales

    @torch.no_grad()
    def _calibrate(self, n_cal, logprint):
        """Centre (mean real feature) and scale (median distance between two real images of random classes) per set,
        from n_cal random real images per GPU; averaged over GPUs so every GPU holds the same values."""
        rows = torch.randint(len(self.real_table), (n_cal,), device=self.device, generator=self.cgen)
        f = {}
        for i in range(0, n_cal, 64):
            with autocast(device_type='cuda', dtype=self.H.amp_dtype_torch):
                out = self.feat(self._latents(rows[i:i + 64]))
            for k, v in out.items():
                if image_level(k, v):
                    f.setdefault(k, []).append(v[:, 0].float())
        keys = [k for k in sorted(f) if keep_set(self.H, k)]
        centres, scales = {}, []
        iu = torch.triu_indices(n_cal, n_cal, 1, device=self.device)
        for k in keys:
            v = torch.cat(f[k])
            c = v.mean(0)
            with fp32_matmul():
                d = sqdist((v - c)[None], (v - c)[None])[0][iu[0], iu[1]].sqrt()
            scales.append(d.median())
            if dist.is_initialized():
                dist.all_reduce(c)
            centres[k] = c / self.W
        scales = torch.stack(scales).clamp_min(1e-6)
        if dist.is_initialized():
            dist.all_reduce(scales)
        self._setup(keys, centres, scales / self.W)
        if logprint is not None and self.rank == 0:
            logprint(f'[gmmd] global MMD on {len(self.keys)} image-level sets, {self.W * self.n_gen} generated (random '
                     f'labels) + {self.W * self.n_real} real (random) per step, scales min/median/max '
                     f'{self.scales.min().item():.4g}/{self.scales.median().item():.4g}/{self.scales.max().item():.4g}, '
                     f'coef {self.coef}')

    def step_inputs(self):
        """This GPU's noise, random labels and random real latents for one step."""
        z = torch.randn(self.n_gen, self.H.latent_dim, device=self.device, generator=self.zgen)
        y = self.classes[torch.randint(len(self.classes), (self.n_gen,), device=self.device, generator=self.cgen)]
        rows = torch.randint(len(self.real_table), (self.n_real,), device=self.device, generator=self.cgen)
        return z, y, self._latents(rows)

    def _gather(self, x):
        if self.W == 1:
            return x
        out = torch.empty((self.W * x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x.contiguous())
        return out

    def loss(self, gen, real):
        """gen (n_gen, C, S, S) with gradients; real (n_real, C, S, S). Returns (loss, stats): loss already multiplied
        by world_size (see class docstring); stats (2, n_sets), detached: this GPU's share of each set's MMD^2 value
        (they sum to the estimate over GPUs) and its mean gen-real kernel."""
        with autocast(device_type='cuda', dtype=self.H.amp_dtype_torch):
            f_gen = self.feat(gen)
            with torch.no_grad():
                f_real = self.feat(real)
        N, M, n = self.W * self.n_gen, self.W * self.n_real, self.n_gen
        stats = torch.zeros(2, len(self.keys), device=self.device)
        total = 0.0
        with autocast(device_type='cuda', enabled=False), fp32_matmul():
            loc = [(f_gen[k][:, 0].float() - self.centres[k]) / self.scales[i] for i, k in enumerate(self.keys)]
            with torch.no_grad():
                sizes = [x.shape[1] for x in loc]
                g_all = self._gather(torch.cat([x.detach() for x in loc], 1)).split(sizes, 1)
                r_all = self._gather(torch.cat([(f_real[k][:, 0].float() - self.centres[k]) / self.scales[i]
                                                for i, k in enumerate(self.keys)], 1)).split(sizes, 1)
            not_self = torch.ones(n, N, device=self.device)
            not_self[torch.arange(n, device=self.device), self._self_cols] = 0.0
            off = 1.0 - torch.eye(M, device=self.device)
            for i, a in enumerate(loc):
                k_gg = torch.exp(-0.5 * sqdist(a[None], g_all[i][None])[0]) * not_self     # (n, N)
                k_gr = torch.exp(-0.5 * sqdist(a[None], r_all[i][None])[0])                # (n, M)
                gg, gr = k_gg.sum(), k_gr.sum()
                total = total + 2.0 * gg / (N * (N - 1)) - 2.0 * gr / (N * M)
                with torch.no_grad():
                    rr = (torch.exp(-0.5 * sqdist(r_all[i][None], r_all[i][None])[0]) * off).sum() / (M * (M - 1))
                    stats[0, i] = gg / (N * (N - 1)) - 2.0 * gr / (N * M) + rr / self.W
                    stats[1, i] = gr / (n * M)
        return self.W * total / len(self.keys), stats

    def epoch_metrics(self, stats_sum, n_steps):
        """stats_sum: (2, n_sets) sum over this GPU's steps of loss()'s stats. Collective: call on every rank."""
        s = stats_sum.clone()
        if dist.is_initialized():
            dist.all_reduce(s, op=dist.ReduceOp.SUM)
        n_steps = max(n_steps, 1)
        per_set = s[0] / n_steps
        k_real = s[1] / (self.W * n_steps)
        out = {'gmmd': per_set.mean().item(), 'gmmd_set_max': per_set.max().item(),
               'gmmd_k_real_med': k_real.median().item()}
        if 'norm_x' in self.keys:
            out['gmmd_norm_x'] = per_set[self.keys.index('norm_x')].item()
        if 'lat_logpow' in self.keys:
            for k in ('lat_logpow', 'lat_patchstd2', 'lat_norm'):
                out[f'gmmd_{k}'] = per_set[self.keys.index(k)].item()
        return out


# Radial frequency bands (inclusive, in FFT index units) of the latent power spectrum for --mmd_global_space latent.
LATENT_BANDS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 13), (14, 16), (17, 23))


def _safe_std(x, dim):
    """Standard deviation with a finite gradient at zero variance."""
    return (x.var(dim=dim) + 1e-6).sqrt()


def latent_image_feats(x):
    """Image-level statistics of SD-VAE latents x (B, C, S, S), as {name: (B, 1, D)} sets (fp32, differentiable):
    channel means and stds, the mean 2x2 / 4x4 patch std per channel, log power in 8 radial frequency bands per
    channel, and the latent norm per element. Used by --mmd_global_space latent in place of the MAE features."""
    with autocast(device_type='cuda', enabled=False):
        x = x if x.dtype == torch.float64 else x.float()    # float64 only for reference checks
        B, C, S, _ = x.shape
        f = {'lat_mean': x.mean(dim=(2, 3)), 'lat_std': _safe_std(x.flatten(2), 2)}
        for p in (2, 4):
            patches = torch.nn.functional.unfold(x, p, stride=p).view(B, C, p * p, -1)
            f[f'lat_patchstd{p}'] = _safe_std(patches, 2).mean(2)
        X = torch.fft.fft2(x - x.mean(dim=(2, 3), keepdim=True))
        P = X.real ** 2 + X.imag ** 2                                               # (B, C, S, S)
        fy = torch.fft.fftfreq(S, device=x.device) * S
        rad = torch.sqrt(fy[:, None] ** 2 + fy[None, :] ** 2).round()
        bands = [P[..., (rad >= lo) & (rad <= hi)].mean(-1) for lo, hi in LATENT_BANDS if (rad >= lo).any()]
        f['lat_logpow'] = torch.log(torch.stack(bands, -1) + 1e-6).flatten(1)      # (B, C * n_bands)
        f['lat_norm'] = x.flatten(1).norm(dim=1, keepdim=True) / math.sqrt(C * S * S)
    return {k: v[:, None] for k, v in f.items()}


class LatentGlobalMMD(MAEGlobalMMD):
    """MAEGlobalMMD on image-level statistics of the SD-VAE latents themselves (latent_image_feats: 6 sets) instead
    of the MAE's image-level features (--mmd_global_space latent). Same estimator, centring, median-distance scales,
    RBF sigma = 1 and gradient bookkeeping; no MAE forward for the global samples. Not compiled (FFT)."""

    def __init__(self, H, mae, real_table, class_ranges, device, logprint=None, feat=None, n_cal=512):
        super().__init__(H, mae, real_table, class_ranges, device, logprint=logprint, feat=latent_image_feats,
                         n_cal=n_cal)
        if logprint is not None and self.rank == 0:
            logprint(f'[gmmd] latent space: sets {self.keys}')

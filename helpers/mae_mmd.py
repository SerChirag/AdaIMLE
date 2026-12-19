"""Class-wise MMD regularizer in Drifting's latent-MAE feature space (--mmd_coef > 0).

Each step, the world is split into groups of --mmd_gpus_per_class GPUs and each group takes one class (the same
class on every GPU of the group), so every step covers world_size / mmd_gpus_per_class classes. Each GPU of a group
generates mmd_n_gen / mmd_gpus_per_class fresh samples of that class with gradients (they ride along in the normal
generator forward, so DDP still sees one forward / backward) and takes mmd_n_real / mmd_gpus_per_class of the class's
real images, a disjoint share per GPU.

Features: the 85 sets of MAEResNet.get_activations with the drift-loss settings (the same sets as the paired MAE
loss): 12 feature maps x {map, mean, std, 2x2 / 4x4 patch means and stds} + norm_x, each a (B, T, D) set of
per-position tokens. Before the kernel, each set is divided by a fixed scale: the median distance between two real
images of the same class at the same position (measured once at startup on 32 classes x 64 images, pooled over
classes and positions). The kernel is then one RBF with sigma = 1, k(x, y) = exp(-|x - y|^2 / 2), applied per set
and per position.

Loss: the unbiased MMD^2 estimate per set and per position,
    MMD^2 = mean_{i != j} k(g_i, g_j) + mean_{r != r'} k(r, r') - 2 mean_{i, r} k(g_i, r),
averaged over positions and over the 85 sets with equal weight, and over the classes of the step. The generated
samples of a class are spread over the GPUs of its group: each GPU keeps gradients through its own samples and
sees the others' (all-gathered within the group) as fixed, with the factor 2 that makes the gen-gen gradient exact.
The gen-real term uses each GPU's own share of real images (unbiased, no real features are exchanged). The
real-real term has no gradient (fixed features and sigma); it is only part of the logged value.
"""
import math
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch import autocast
from torch.utils.checkpoint import checkpoint

ACT_KWARGS = dict(patch_mean_size=[2, 4], patch_std_size=[2, 4], use_std=True, use_mean=True, every_k_block=2)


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
    """(T, n, D) x (T, m, D) float32 -> (T, n, m) squared distances (no sqrt: finite gradient at 0)."""
    return (a.pow(2).sum(-1, keepdim=True) + b.pow(2).sum(-1).unsqueeze(1)
            - 2.0 * torch.bmm(a, b.transpose(1, 2))).clamp_min(0.0)


def set_terms(g_loc, g_all_cs, real, mu, scale, self_cols):
    """Kernel terms of one feature set, in fp32.

    g_loc (n, T, D) this GPU's generated features (with grad); g_all_cs (N, T, D) all generated features of the
    class, already centred and scaled (detached; this GPU's own rows at self_cols); real (R, T, D); mu (T, D) the
    set's fixed centre (mean real feature, the same on every GPU: only reduces cancellation in sqdist); scale: the
    set's fixed distance scale.
    Returns (gg_sum, gr_mean): per-position sum over i in g_loc, j != i in g_all of k(g_i, g_j), and per-position
    mean over (i, r) of k(g_i, r), both averaged over positions."""
    with fp32_matmul():
        a = ((g_loc.float() - mu) / scale).transpose(0, 1)       # (T, n, D)
        A = g_all_cs.float().transpose(0, 1)                     # (T, N, D)
        r = ((real.float() - mu) / scale).transpose(0, 1)        # (T, R, D)
        k_gg = torch.exp(-0.5 * sqdist(a, A))                    # (T, n, N)
        n, N = k_gg.shape[1], k_gg.shape[2]
        not_self = torch.ones(n, N, device=k_gg.device, dtype=k_gg.dtype)
        not_self[torch.arange(n, device=k_gg.device), self_cols] = 0.0
        gg_sum = (k_gg * not_self).sum(dim=(1, 2)).mean()
        gr_mean = torch.exp(-0.5 * sqdist(a, r)).mean()
    return gg_sum, gr_mean


class MAEMMD:
    def __init__(self, H, mae, real_table, class_ranges, device, logprint=None):
        self.H = H
        self.mae = mae                                        # frozen MAEResNet, shared with the paired MAE loss
        self.real_table = real_table                          # (N_data, C*S*S) real latents on the GPU, class-sorted
        self.class_ranges = class_ranges                      # class -> (start, end) rows of real_table
        self.device = device
        self.coef = float(H.mmd_coef)
        self.W = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.G = int(H.mmd_gpus_per_class)
        if self.W % self.G:
            raise ValueError(f'--mmd_gpus_per_class {self.G} must divide the number of GPUs ({self.W}).')
        if H.mmd_n_gen % self.G or H.mmd_n_real % self.G:
            raise ValueError('--mmd_n_gen and --mmd_n_real must be multiples of --mmd_gpus_per_class.')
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
        self.feat = torch.compile(self._features) if getattr(H, 'compile', False) else self._features
        self.zgen = torch.Generator(device=device).manual_seed(int(H.seed) + 104729 * (self.rank + 1))
        self.comm_dtype = torch.bfloat16                      # generated features are shared in bf16 (centred, scaled)
        self._epoch, self._order = None, None
        self.keys, self.scales = None, None
        self._compute_scales(logprint)
        self._self_cols = torch.arange(self.n_loc, device=device) + self.pos * self.n_loc

    def _features(self, x):
        return self.mae.get_activations(x, **ACT_KWARGS)

    def _latents(self, rows):
        H = self.H
        return self.real_table.index_select(0, rows).view(len(rows), H.image_channels, H.latent_spatial_size,
                                                          H.latent_spatial_size)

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
        self.keys = sorted(vals)
        scales = torch.stack([torch.cat(vals[k]).median() for k in self.keys]).clamp_min(1e-6)
        shapes = [sums[k].shape for k in self.keys]
        centres = torch.cat([(sums[k] / count).flatten() for k in self.keys])
        if dist.is_initialized():                             # identical on every rank
            dist.broadcast(scales, src=0)
            dist.broadcast(centres, src=0)
        self.scales = scales
        self.centres = {k: c.view(s) for k, c, s in
                        zip(self.keys, centres.split([math.prod(s) for s in shapes]), shapes)}
        if logprint is not None and self.rank == 0:
            logprint(f'[mmd] {len(self.keys)} feature sets, scales min/median/max '
                     f'{scales.min().item():.4g}/{scales.median().item():.4g}/{scales.max().item():.4g}; '
                     f'{self.n_classes_step} classes per step, {self.H.mmd_n_gen} generated + '
                     f'{self.H.mmd_n_real} real per class, coef {self.coef}')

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

    def _gather(self, cs_loc):
        """cs_loc: this GPU's generated features per set, centred and scaled, detached, in comm_dtype (n, T, D).
        Returns all generated features of the class, (N, T, D) per set, this GPU's rows at self._self_cols."""
        if self.G == 1:
            return cs_loc
        shapes = [cs_loc[k].shape[1:] for k in self.keys]
        flat = torch.cat([cs_loc[k].reshape(self.n_loc, -1) for k in self.keys], dim=1).contiguous()
        out = torch.empty((self.G * self.n_loc, flat.shape[1]), dtype=flat.dtype, device=flat.device)
        dist.all_gather_into_tensor(out, flat, group=self.pg)
        sizes = [math.prod(s) for s in shapes]
        return {k: p.reshape(self.G * self.n_loc, *s) for k, p, s in zip(self.keys, out.split(sizes, dim=1), shapes)}

    def loss(self, gen, real):
        """gen (n_loc, C, S, S): this GPU's MMD samples, with gradients; real (r_loc, C, S, S).
        Returns (loss, stats): loss is already multiplied by mmd_gpus_per_class, so after DDP averages the gradients
        over all GPUs it is the gradient of the mean over the step's classes of MMD^2; stats (3, n_sets), detached:
        this GPU's share of each set's MMD^2 value, its mean gen-real kernel, its mean gen-gen kernel."""
        with autocast(device_type='cuda', dtype=self.H.amp_dtype_torch):
            f_gen = self.feat(gen)
            with torch.no_grad():
                f_real = self.feat(real)
        N, n, G = self.G * self.n_loc, self.n_loc, self.G
        stats = torch.zeros(3, len(self.keys), device=self.device)
        with autocast(device_type='cuda', enabled=False):        # kernel math in fp32
            mus, cs_loc = self.centres, {}
            with torch.no_grad(), fp32_matmul():
                for i, k in enumerate(self.keys):
                    scale = self.scales[i]
                    rc = ((f_real[k].float() - mus[k]) / scale).transpose(0, 1)           # (T, R, D)
                    R = rc.shape[1]
                    k_rr = torch.exp(-0.5 * sqdist(rc, rc))
                    stats[0, i] = ((k_rr.sum(dim=(1, 2)) - R) / (R * (R - 1))).mean() / G  # real-real share
                    cs_loc[k] = ((f_gen[k].detach().float() - mus[k]) / scale).to(self.comm_dtype)
            cs_all = self._gather(cs_loc)
            total = 0.0
            for i, k in enumerate(self.keys):
                gg_sum, gr_mean = checkpoint(set_terms, f_gen[k], cs_all[k], f_real[k], mus[k], self.scales[i],
                                             self._self_cols, use_reentrant=False)
                # gradient surrogate: x2 on the gen-gen term because the partner of each pair is held fixed
                total = total + 2.0 * gg_sum / (N * (N - 1)) - 2.0 * gr_mean / G
                stats[0, i] += gg_sum.detach() / (N * (N - 1)) - 2.0 * gr_mean.detach() / G
                stats[1, i] = gr_mean.detach()
                stats[2, i] = gg_sum.detach() / (n * (N - 1))
        return G * total / len(self.keys), stats

    def epoch_metrics(self, stats_sum, n_steps):
        """stats_sum: (3, n_sets) sum over this GPU's steps of loss()'s stats. Collective: call on every rank."""
        s = stats_sum.clone()
        if dist.is_initialized():
            dist.all_reduce(s, op=dist.ReduceOp.SUM)
        n_steps = max(n_steps, 1)
        per_set = s[0] / (self.n_classes_step * n_steps)      # MMD^2 per set, mean over classes and steps
        k_real = s[1] / (self.W * n_steps)
        k_gen = s[2] / (self.W * n_steps)
        return {'mmd': per_set.mean().item(), 'mmd_set_max': per_set.max().item(),
                'mmd_k_real_min': k_real.min().item(), 'mmd_k_real_med': k_real.median().item(),
                'mmd_k_real_max': k_real.max().item(), 'mmd_k_gen_med': k_gen.median().item()}

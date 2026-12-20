"""Latent- and pixel-statistics diagnostic: are generated SD-VAE latents too smooth / too busy vs real ones?

For each checkpoint (IMLEDiT-L/2 EMA), generates N = n_per_class x 1000 latents (z ~ N(0, I) with the same seed
for every model, class i % 1000) and compares them with N real training latents (n_per_class random per class):
  latents : per-channel mean/std, per-image norm, per-image spatial std, radially averaged power spectrum
            (gen/real ratio in low/mid/high bands), per-image high-frequency energy fraction (tails vs real
            1st/99th percentiles), 4x4 patch std and the fraction of flat patches (below real 5th percentile).
  pixels  : on the first decode_n of each set, VAE-decoded: HSV saturation, fraction of highly saturated pixels,
            Laplacian (high-frequency) energy, distinct colours after 5-bit quantisation (posterisation).
Also writes, per model, a grid of the decode of the 16 smoothest and 16 busiest samples (latent HF fraction).
Usage: python evaluation/latent_stats.py --out DIR --ckpt name=path [--ckpt name=path ...]
"""
import argparse, json, os, sys
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKL
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', action='append', required=True, help='name=path to an EMA state dict')
ap.add_argument('--out', required=True)
ap.add_argument('--n_per_class', type=int, default=10)
ap.add_argument('--decode_n', type=int, default=2000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--batch', type=int, default=250)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev, SF, C = 'cuda', 0.18215, 1000
N = a.n_per_class * C
labels = torch.arange(N) % C

# ---------------- real latents (n_per_class per class, fixed seed) ----------------
lat = torch.load('cache/imagenet200pc.pt', map_location='cpu', weights_only=True)
lab = torch.load('cache/imagenet200pc.labels.pt', map_location='cpu', weights_only=True)
rng = np.random.default_rng(a.seed)
src = np.empty(N, dtype=np.int64)
for c in range(C):
    cidx = (lab == c).nonzero().flatten().numpy()
    pick = rng.choice(cidx, a.n_per_class, replace=False)
    src[np.arange(a.n_per_class) * C + c] = pick          # sample i has class i % C, like the generated set
real = lat[torch.from_numpy(src)].float().view(N, 4, 32, 32)
del lat

vae = AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse').to(dev).eval()


def gen_latents(path):
    from dit_models import IMLEDiT_models
    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = IMLEDiT_models['IMLEDiT-L/2'](input_size=32, in_channels=4, num_classes=C)
    m = Wrap()
    sd = torch.load(path, map_location='cpu', weights_only=True)
    m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}, strict=True)
    dit = m.decoder.to(dev).eval()
    g = torch.Generator(device=dev).manual_seed(a.seed)
    out = []
    with torch.inference_mode():
        for s in range(0, N, a.batch):
            y = labels[s:s + a.batch].to(dev)
            z = torch.randn(len(y), dit.latent_dim, device=dev, generator=g)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out.append(dit(z, y).float().cpu())
    del dit, m
    torch.cuda.empty_cache()
    return torch.cat(out)


@torch.inference_mode()
def decode(L):
    xs = []
    for s in range(0, len(L), 50):
        x = vae.decode(L[s:s + 50].to(dev) / SF).sample.float()
        xs.append(((x + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).cpu())
    return torch.cat(xs)                                        # (n, 3, 256, 256) uint8


# radial frequency index for a 32x32 FFT
fy = torch.fft.fftfreq(32) * 32
rad = torch.sqrt(fy[:, None] ** 2 + fy[None, :] ** 2).round().long()      # 0 .. 23
NB = int(rad.max()) + 1
BANDS = {'low(1-4)': (1, 4), 'mid(5-10)': (5, 10), 'high(11+)': (11, NB - 1)}


@torch.inference_mode()
def latent_feats(L):
    L = L.to(dev)
    f = {}
    f['ch_mean'] = L.mean(dim=(0, 2, 3)).cpu()
    f['ch_std'] = L.std(dim=(0, 2, 3)).cpu()
    f['img_norm'] = L.flatten(1).norm(dim=1).div(64.0).cpu()                         # /sqrt(4096)
    f['img_spatial_std'] = L.std(dim=(2, 3)).mean(1).cpu()
    X = torch.fft.fft2(L - L.mean(dim=(2, 3), keepdim=True))
    P = X.real ** 2 + X.imag ** 2                                                   # (N, 4, 32, 32)
    r = rad.to(dev)
    psd = torch.zeros(L.shape[0], 4, NB, device=dev).index_add_(2, r.flatten(), P.flatten(2))
    f['psd'] = psd.mean(0).cpu()                                                    # (4, NB)
    e = psd.sum(1)                                                                  # (N, NB) over channels
    f['hf_frac'] = (e[:, 11:].sum(1) / e[:, 1:].sum(1).clamp_min(1e-12)).cpu()      # per image
    patches = F.unfold(L, kernel_size=4, stride=4)                                  # (N, 4*16, 64)
    pstd = patches.view(L.shape[0], 4, 16, 64).std(dim=2).mean(1)                   # (N, 64) mean over channels
    f['patch_std'] = pstd.flatten().cpu()
    return f


@torch.inference_mode()
def pixel_feats(X):
    x = X.to(dev).float() / 255.0                                                   # (n, 3, H, W)
    mx, mn = x.max(1).values, x.min(1).values
    sat = (mx - mn) / mx.clamp_min(1e-6)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    lap = F.conv2d(gray, torch.tensor([[[[0, 1, 0], [1, -4, 1], [0, 1, 0]]]], device=dev, dtype=gray.dtype))
    q = (X.to(dev).long() >> 3)
    codes = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    ncol = torch.tensor([codes[i].unique().numel() for i in range(len(codes))], dtype=torch.float)
    return {'saturation': sat.mean(dim=(1, 2)).cpu(),
            'frac_highsat': ((sat > 0.8) & (mx > 0.3)).float().mean(dim=(1, 2)).cpu(),
            'laplacian_energy': lap.pow(2).mean(dim=(1, 2, 3)).cpu(),
            'n_colors_5bit': ncol}


def grid(X, path, ncol=8):
    n = len(X); rows = (n + ncol - 1) // ncol
    im = Image.new('RGB', (ncol * 128, rows * 128), 'white')
    for i in range(n):
        im.paste(Image.fromarray(X[i].permute(1, 2, 0).numpy()).resize((128, 128), Image.LANCZOS),
                 ((i % ncol) * 128, (i // ncol) * 128))
    im.save(path, quality=90)


print(f'real: {N} latents; decoding {a.decode_n}', flush=True)
R = latent_feats(real)
RP = pixel_feats(decode(real[:a.decode_n]))
hf_lo, hf_hi = np.percentile(R['hf_frac'].numpy(), [1, 99])
pstd_lo = np.percentile(R['patch_std'].numpy(), 5)

summary = {'real': {}}
def summarise(name, Fl, Fp):
    s = {
        'ch_mean': [round(v, 4) for v in Fl['ch_mean'].tolist()],
        'ch_std': [round(v, 4) for v in Fl['ch_std'].tolist()],
        'img_norm_mean': float(Fl['img_norm'].mean()), 'img_norm_std': float(Fl['img_norm'].std()),
        'img_spatial_std_mean': float(Fl['img_spatial_std'].mean()),
        'hf_frac_mean': float(Fl['hf_frac'].mean()),
        'pct_too_smooth(<real p1 hf)': 100 * float((Fl['hf_frac'] < hf_lo).float().mean()),
        'pct_too_busy(>real p99 hf)': 100 * float((Fl['hf_frac'] > hf_hi).float().mean()),
        'patch_std_mean': float(Fl['patch_std'].mean()),
        'pct_flat_patches(<real p5)': 100 * float((Fl['patch_std'] < pstd_lo).float().mean()),
    }
    for b, (lo, hi) in BANDS.items():
        s[f'psd_ratio_{b}'] = float(Fl['psd'][:, lo:hi + 1].sum() / R['psd'][:, lo:hi + 1].sum())
    for k, v in Fp.items():
        s[f'px_{k}_mean'] = float(v.mean())
    summary[name] = s

summarise('real', R, RP)
for spec in a.ckpt:
    name, path = spec.split('=', 1)
    print(f'{name}: generating {N} from {path}', flush=True)
    G = gen_latents(path)
    Fl = latent_feats(G)
    Xd = decode(G[:a.decode_n])
    summarise(name, Fl, pixel_feats(Xd))
    order = torch.argsort(Fl['hf_frac'])
    grid(decode(G[order[:16]]), f'{a.out}/{name}-smoothest16.jpg')
    grid(decode(G[order[-16:]]), f'{a.out}/{name}-busiest16.jpg')
    torch.save({'psd': Fl['psd'], 'hf_frac': Fl['hf_frac']}, f'{a.out}/{name}-feats.pt')
torch.save({'psd': R['psd'], 'hf_frac': R['hf_frac']}, f'{a.out}/real-feats.pt')

with open(f'{a.out}/summary.json', 'w') as fh:
    json.dump(summary, fh, indent=1)
keys = [k for k in summary['real'] if not k.startswith('ch_')]
names = list(summary)
print('\n' + 'metric'.ljust(34) + ''.join(n[:12].rjust(13) for n in names))
for k in keys:
    print(k[:34].ljust(34) + ''.join(f'{summary[n][k]:13.4f}' for n in names))
for k in ('ch_mean', 'ch_std'):
    for n in names:
        print(f'{k} {n}: {summary[n][k]}')

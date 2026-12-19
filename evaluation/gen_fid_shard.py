"""Write one shard of a 50k FID sample set as PNGs (<out>/<i>.png), on one GPU, with little memory.
  model: i-th sample = IMLEDiT-L/2 checkpoint, z ~ N(0, I), class i % 1000 (as --mode eval_fid).
  data : i-th image = a training latent of class i % 1000 (n_per_class random per class, seed 0), VAE-decoded.
Decoding and uint8 conversion match Sampler.sample (fp32 VAE decode, (x+1)*127.5 clipped, truncated).
Usage: python evaluation/gen_fid_shard.py {model <ckpt>|data} <out_dir> <shard> <n_shards> [--n 50000] [--seed 0]"""
import argparse, os, sys
import numpy as np, torch
from PIL import Image
from diffusers import AutoencoderKL
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser()
ap.add_argument('kind', choices=['model', 'data'])
ap.add_argument('rest', nargs='+')
ap.add_argument('--n', type=int, default=50000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--batch', type=int, default=50)
a = ap.parse_args()
if a.kind == 'model':
    ckpt, out, shard, n_shards = a.rest[0], a.rest[1], int(a.rest[2]), int(a.rest[3])
else:
    out, shard, n_shards = a.rest[0], int(a.rest[1]), int(a.rest[2])
os.makedirs(out, exist_ok=True)
dev, SF, C = 'cuda', 0.18215, 1000
idx = list(range(shard, a.n, n_shards))
labels = torch.tensor([i % C for i in idx])

vae = AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse').to(dev).eval()
if a.kind == 'model':
    from dit_models import IMLEDiT_models
    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = IMLEDiT_models['IMLEDiT-L/2'](input_size=32, in_channels=4, num_classes=C)
    m = Wrap()
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}, strict=True)
    dit = m.decoder.to(dev).eval()
    g = torch.Generator(device=dev).manual_seed(a.seed * 1000 + shard)
else:
    lat = torch.load('cache/imagenet200pc.pt', map_location='cpu', weights_only=True)
    lab = torch.load('cache/imagenet200pc.labels.pt', map_location='cpu', weights_only=True)
    per = a.n // C
    rng = np.random.default_rng(a.seed)
    pick = {}
    for c in range(C):
        cidx = (lab == c).nonzero().flatten().numpy()
        pick[c] = rng.choice(cidx, per, replace=False)            # same choice on every shard (same seed)
    src = torch.tensor([pick[i % C][i // C] for i in idx])

with torch.inference_mode():
    for s in range(0, len(idx), a.batch):
        y = labels[s:s + a.batch].to(dev)
        if a.kind == 'model':
            z = torch.randn(len(y), dit.latent_dim, device=dev, generator=g)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                l = dit(z, y).float()
        else:
            l = lat[src[s:s + a.batch]].float().view(-1, 4, 32, 32).to(dev)
        x = vae.decode(l / SF).sample.float()
        x = ((x + 1.0) * 127.5).clamp(0, 255).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        for j, im in enumerate(x):
            Image.fromarray(im).save(os.path.join(out, f'{idx[s + j]}.png'))
print(f'shard {shard}/{n_shards}: wrote {len(idx)} images to {out}')

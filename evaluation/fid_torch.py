"""
GPU (PyTorch) replacement for evaluation/evaluator.py: FID, Inception Score, precision and recall of a
sample set against the ADM ImageNet reference batch (e.g. VIRTUAL_imagenet256_labeled.npz).

Same recipe as the ADM evaluator, with the pytorch-fid port of the TF Inception graph
(pt_inception-2015-12-05, which reproduces the TF pool_3 activations) in place of TensorFlow:
  FID       : pool_3 (2048-d) statistics of the samples vs the reference npz's stored mu / sigma.
  IS        : softmax of the 1008-way Inception logits, mean over splits of 5000 of exp(E[KL(p(y|x) || p(y))]).
  P / R     : k=3 manifolds (squared L2 on pool_3) of the 10k reference images (arr_0) and of the samples;
              precision = share of samples inside the reference manifold, recall = share of reference
              images inside the sample manifold.
  sFID      : not computed (needs the TF mixed_6/conv spatial features).
Reference pool_3 features / logits of arr_0 are computed once and cached next to the reference npz.

Numbers are close to, not bit-identical with, evaluator.py (different resize kernel and float math).

Usage:
  python evaluation/fid_torch.py evaluation/VIRTUAL_imagenet256_labeled.npz <samples.npz | folder of PNGs>
      [--batch 500] [--device cuda:0] [--out metrics.json]
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from pytorch_fid.inception import InceptionV3, fid_inception_v3


class _Arr(Dataset):
    def __init__(self, arr):
        self.arr = arr

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        return torch.from_numpy(np.ascontiguousarray(self.arr[i]))


class _Folder(Dataset):
    """<folder>/<i>.png for i = 0..N-1 (generate_and_save's naming), else every image file sorted."""

    def __init__(self, folder):
        exts = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
        files = [f for f in os.listdir(folder) if f.lower().endswith(exts)]
        stems = [os.path.splitext(f)[0] for f in files]
        if all(s.isdigit() for s in stems):
            files = [f for _, f in sorted(zip(map(int, stems), files))]
        else:
            files.sort()
        self.paths = [os.path.join(folder, f) for f in files]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return torch.from_numpy(np.asarray(Image.open(self.paths[i]).convert('RGB'), dtype=np.uint8).copy())


class PoolAndLogits(torch.nn.Module):
    """pytorch-fid InceptionV3 (pool_3) plus the 1008-way fc of the same FID weights, for IS."""

    def __init__(self):
        super().__init__()
        self.pool = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]], resize_input=True,
                                normalize_input=True, use_fid_inception=True)
        self.fc = fid_inception_v3().fc

    def forward(self, x_uint8_nhwc):
        x = x_uint8_nhwc.permute(0, 3, 1, 2).float().div_(255.0)
        pool = self.pool(x)[0].flatten(1)
        return pool, self.fc(pool)


@torch.inference_mode()
def extract(model, dataset, device, batch, workers=16):
    loader = DataLoader(dataset, batch_size=batch, num_workers=workers, pin_memory=True)
    pools, logits = [], []
    for x in tqdm(loader, desc='inception', leave=False):
        p, l = model(x.to(device, non_blocking=True))
        pools.append(p.double().cpu())
        logits.append(l.double().cpu())
    return torch.cat(pools).numpy(), torch.cat(logits).numpy()


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Same as evaluator.py (sqrtm, eps offset fallback, drop a negligible imaginary part)."""
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f'Imaginary component {np.max(np.abs(covmean.imag))}')
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def inception_score(logits, split_size=5000):
    """evaluator.py's Evaluator.compute_inception_score on softmax(logits)."""
    p = torch.from_numpy(logits).softmax(dim=1).numpy()
    scores = []
    for i in range(0, len(p), split_size):
        part = p[i:i + split_size]
        kl = part * (np.log(part) - np.log(np.expand_dims(np.mean(part, 0), 0)))
        scores.append(np.exp(np.mean(np.sum(kl, 1))))
    return float(np.mean(scores))


def _sq_dists(a, b):
    return (a.pow(2).sum(1, keepdim=True) + b.pow(2).sum(1)[None] - 2 * a @ b.T).clamp_min_(0)


@torch.inference_mode()
def manifold_radii(feats, device, k=3, chunk=10000):
    """Squared distance to the k-th nearest neighbour (self excluded), as evaluator.py's ManifoldEstimator."""
    f = torch.from_numpy(feats).float().to(device)
    out = []
    for i in range(0, len(f), chunk):
        out.append(_sq_dists(f[i:i + chunk], f).topk(k + 1, dim=1, largest=False).values[:, k])
    return torch.cat(out)


@torch.inference_mode()
def precision_recall(ref, sample, device, k=3, chunk=10000):
    r_ref, r_smp = manifold_radii(ref, device, k, chunk), manifold_radii(sample, device, k, chunk)
    fr, fs = torch.from_numpy(ref).float().to(device), torch.from_numpy(sample).float().to(device)
    ref_in = torch.zeros(len(fr), dtype=torch.bool, device=device)   # ref point inside sample manifold
    smp_in = torch.zeros(len(fs), dtype=torch.bool, device=device)   # sample inside ref manifold
    for i in range(0, len(fr), chunk):
        for j in range(0, len(fs), chunk):
            d = _sq_dists(fr[i:i + chunk], fs[j:j + chunk])
            ref_in[i:i + chunk] |= (d <= r_smp[None, j:j + chunk]).any(1)
            smp_in[j:j + chunk] |= (d <= r_ref[i:i + chunk, None]).any(0)
    return smp_in.float().mean().item(), ref_in.float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref_batch')
    ap.add_argument('sample_batch', help='npz with arr_0 (N,H,W,3) uint8, or a folder of images')
    ap.add_argument('--batch', type=int, default=500)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=None, help='write the metrics as JSON here')
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device(args.device)
    model = PoolAndLogits().to(device).eval()

    cache = os.path.splitext(args.ref_batch)[0] + '.pytorch_fid_pool3_logits.npz'
    with np.load(args.ref_batch) as ref:
        mu_ref, sigma_ref = ref['mu'].astype(np.float64), ref['sigma'].astype(np.float64)
        if os.path.exists(cache):
            with np.load(cache) as c:
                ref_pool = c['pool']
        else:
            print('computing reference activations (once; cached to', cache + ')')
            ref_pool, ref_logits = extract(model, _Arr(ref['arr_0']), device, args.batch)
            np.savez(cache, pool=ref_pool, logits=ref_logits)

    if os.path.isdir(args.sample_batch):
        ds = _Folder(args.sample_batch)
    else:
        with np.load(args.sample_batch) as s:
            ds = _Arr(s['arr_0'])
    print(f'{len(ds)} samples from {args.sample_batch}')
    pool, logits = extract(model, ds, device, args.batch)

    mu, sigma = pool.mean(0), np.cov(pool, rowvar=False)
    metrics = {'n_samples': len(ds),
               'inception_score': inception_score(logits),
               'fid': frechet_distance(mu, sigma, mu_ref, sigma_ref)}
    metrics['precision'], metrics['recall'] = precision_recall(ref_pool, pool, device)
    metrics['seconds'] = round(time.time() - t0, 1)
    for k in ('inception_score', 'fid', 'precision', 'recall'):
        print(f'{k}: {metrics[k]:.4f}')
    print(f'({metrics["seconds"]} s)')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(metrics, f, indent=1)


if __name__ == '__main__':
    main()

"""
Build a Sampler latent cache (helpers/cache_utils.py format) from precomputed
ImageNet-256 sd-vae-ft-mse latents, keeping N random images per class.

Source: yuanchenyang/imagenet-256-sd-vae-ft-mse-latents (parquet; posterior MEAN,
unscaled, (4, 32, 32) per image, ADM center crop, label 0-999).

Output matches what Sampler.init_projection writes/reads:
  <cache_dir>/<key>.pt    float32 (num_classes * per_class, 4*32*32), CHW-flattened,
                          multiplied by the VAE scaling factor 0.18215, sorted by class
  <cache_dir>/<key>.meta  {"dataset_size": N}
plus sidecars (not read by the training code):
  <key>.labels.pt         int64 (N,) class label of each row
  <key>.indices.pt        int64 (N,) row index into the concatenated parquet shards
  <key>.info.json         how the file was made

Note: the code's own encoder samples the posterior (latent_dist.sample()); this
dataset stores only the mean, so these targets are posterior means.
"""
import argparse
import glob
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from helpers.cache_utils import latent_cache_key, save_latent_cache

SCALING_FACTOR = 0.18215  # stabilityai/sd-vae-ft-mse config.scaling_factor
LATENT_SHAPE = (4, 32, 32)


def column_to_numpy(col, n_rows):
    """Nested-list Array3D arrow column -> float32 (n_rows, 4, 32, 32)."""
    arr = col.combine_chunks()
    while pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type) or pa.types.is_fixed_size_list(arr.type):
        arr = arr.flatten()
    return arr.to_numpy(zero_copy_only=False).astype(np.float32).reshape(n_rows, *LATENT_SHAPE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='/localscratch/cva19/imagenet256_sdvae_ft_mse_latents')
    p.add_argument('--cache_dir', default='./cache')
    p.add_argument('--per_class', type=int, default=200)
    p.add_argument('--num_classes', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--column', default='latent_mean', choices=['latent_mean', 'latent_mean_flip'])
    # Cache-key fields: must match the flags of the run that will read the cache.
    p.add_argument('--dataset', default='imagenet_folder')
    p.add_argument('--cache_dataset_id', default='imagenet256_sdvae_ft_mse_200pc')
    p.add_argument('--data_root', default='')
    p.add_argument('--image_size', type=int, default=256)
    p.add_argument('--latent_spatial_size', type=int, default=32)
    p.add_argument('--autoencoder_type', default='kl')
    p.add_argument('--autoencoder_name_or_path', default='stabilityai/sd-vae-ft-mse')
    args = p.parse_args()

    shards = sorted(glob.glob(os.path.join(args.src, 'train-*.parquet')))
    assert shards, f'no parquet shards in {args.src}'

    # 1) Labels only (cheap column read) -> global row index of every image.
    labels, offsets = [], [0]
    for f in shards:
        lab = pq.read_table(f, columns=['label'])['label'].to_numpy()
        labels.append(lab)
        offsets.append(offsets[-1] + len(lab))
    labels = np.concatenate(labels)
    print(f'{len(shards)} shards, {len(labels)} rows')

    # 2) per_class random rows from each class, fixed seed; class-sorted output.
    rng = np.random.default_rng(args.seed)
    chosen = []
    for c in range(args.num_classes):
        idx = np.flatnonzero(labels == c)
        assert len(idx) >= args.per_class, f'class {c} has only {len(idx)} images'
        chosen.append(np.sort(rng.choice(idx, size=args.per_class, replace=False)))
    chosen = np.concatenate(chosen)  # class-major, ascending row within class
    N = len(chosen)

    # 3) Gather latents shard by shard.
    out = torch.empty(N, int(np.prod(LATENT_SHAPE)), dtype=torch.float32)
    for s, f in enumerate(shards):
        lo, hi = offsets[s], offsets[s + 1]
        pos = np.flatnonzero((chosen >= lo) & (chosen < hi))
        if len(pos) == 0:
            continue
        tbl = pq.read_table(f, columns=[args.column, 'label']).take(chosen[pos] - lo)
        assert np.array_equal(tbl['label'].to_numpy(), labels[chosen[pos]])
        lat = column_to_numpy(tbl[args.column], len(pos)) * SCALING_FACTOR
        out[torch.from_numpy(pos)] = torch.from_numpy(lat.reshape(len(pos), -1))
        print(f'  shard {s:2d}: {len(pos)} rows')

    labels_out = torch.from_numpy(labels[chosen].astype(np.int64))
    assert torch.all(labels_out[1:] >= labels_out[:-1]), 'output must be class-sorted'
    assert torch.isfinite(out).all()

    key = latent_cache_key(
        data_root=args.data_root,
        dataset_type=args.dataset,
        image_size=args.image_size,
        latent_spatial_size=args.latent_spatial_size,
        autoencoder_type=args.autoencoder_type,
        autoencoder_name_or_path=args.autoencoder_name_or_path,
        image_channels=LATENT_SHAPE[0],
        num_classes=args.num_classes,
        sorted_by_class=args.num_classes > 0,
        cache_dataset_id=args.cache_dataset_id,
    )
    save_latent_cache(args.cache_dir, key, out)
    base = os.path.join(args.cache_dir, key)
    torch.save(labels_out, base + '.labels.pt')
    torch.save(torch.from_numpy(chosen.astype(np.int64)), base + '.indices.pt')
    with open(base + '.info.json', 'w') as fh:
        json.dump({**vars(args), 'num_rows': N, 'scaling_factor': SCALING_FACTOR,
                   'source': 'yuanchenyang/imagenet-256-sd-vae-ft-mse-latents',
                   'layout': 'float32 (N, C*H*W) CHW-flattened, class-sorted, posterior mean'},
                  fh, indent=2)
    print(f'shape {tuple(out.shape)}  mean {out.mean():.4f}  std {out.std():.4f}')
    print(f'key: {key}')


if __name__ == '__main__':
    main()

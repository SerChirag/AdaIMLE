"""In-memory FID + improved precision/recall for the in-training metric pass.

The folder pipeline (train.py: generate_and_save -> {save_dir}/fid/*.png, then
cleanfid.fid.compute_fid(real_dir, fid_dir) and compute_prec_recall(real_dir, fid_dir)) writes
thousands of PNGs per pass. PNG is lossless, so the uint8 arrays that were written are exactly
what those functions read back. This module applies the same preprocessing to the arrays
directly, so the numbers match the folder pipeline without touching the disk:

  FID   : cleanfid "clean" mode -- build_resizer('clean') on the HxWx3 uint8 array, then
          ToTensor()*255 if the resizer returns uint8 / ToTensor() if float32 (as in
          cleanfid.utils.ResizeDataset), then build_feature_extractor('clean') features.
  P / R : helpers/improved_precision_recall.py -- PIL image -> Resize([224, 224]) -> ToTensor
          -> Normalize(ImageNet) -> vgg16.features -> classifier[:4] (fc2), k=3 manifolds.

Real-image features (Inception mu/sigma and the VGG manifold) are computed once from the
dataset folder with the original folder code and cached for the rest of the run.
"""
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torchvision import transforms

from helpers.improved_precision_recall import (IPR, Manifold, compute_metric,
                                               compute_pairwise_distances, distances2radii)
from helpers.utils import get_world_size, is_main_process


class InMemoryMetrics:
    def __init__(self, real_dir, device, inception_batch=32, vgg_batch=50, k=3):
        from cleanfid.features import build_feature_extractor
        from cleanfid.resize import build_resizer
        from cleanfid.fid import get_folder_features

        self.device = device
        self.inception_batch = inception_batch
        self.vgg_batch = vgg_batch
        self.k = k
        self.fid_model = build_feature_extractor('clean', device, use_dataparallel=False)
        self.fn_resize = build_resizer('clean')
        self.to_tensor = transforms.ToTensor()
        self.vgg_tf = transforms.Compose([
            transforms.Resize([224, 224]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.ipr = IPR(batch_size=vgg_batch, k=k, num_samples=10000)

        self.mu_real = self.sigma_real = None
        if is_main_process():
            # Same calls (and defaults) as the folder pipeline used for the real side.
            feats = get_folder_features(real_dir, self.fid_model, num_workers=0, batch_size=32,
                                        device=device, mode='clean', verbose=False)
            self.mu_real = np.mean(feats, axis=0)
            self.sigma_real = np.cov(feats, rowvar=False)
            with torch.inference_mode():
                self.ipr.compute_manifold_ref(real_dir)

    @torch.inference_mode()
    def inception_features(self, imgs):
        """imgs: (N, H, W, 3) uint8 -> (N, 2048) float32."""
        out = []
        for s in range(0, len(imgs), self.inception_batch):
            batch = []
            for img in imgs[s:s + self.inception_batch]:
                r = self.fn_resize(img)
                t = self.to_tensor(np.array(r)) * 255 if r.dtype == 'uint8' else self.to_tensor(r)
                batch.append(t)
            out.append(self.fid_model(torch.stack(batch).to(self.device)).detach().cpu().numpy())
        return np.concatenate(out)

    @torch.inference_mode()
    def vgg_features(self, imgs):
        """imgs: (N, H, W, 3) uint8 -> (N, 4096) VGG16 fc2 features."""
        vgg = self.ipr.vgg16
        out = []
        for s in range(0, len(imgs), self.vgg_batch):
            batch = torch.stack([self.vgg_tf(Image.fromarray(img)) for img in imgs[s:s + self.vgg_batch]])
            x = vgg.features(batch.to(self.device)).view(-1, 7 * 7 * 512)
            out.append(vgg.classifier[:4](x).cpu().numpy())
        return np.concatenate(out)

    def score(self, local_imgs):
        """local_imgs: this rank's (n, H, W, 3) uint8 samples. Features are extracted on every
        rank and gathered to rank 0. Returns (fid, precision, recall) on rank 0, Nones elsewhere."""
        inc, vgg = self.inception_features(local_imgs), self.vgg_features(local_imgs)
        if get_world_size() > 1:
            gathered = [None] * get_world_size() if is_main_process() else None
            dist.gather_object((inc, vgg), gathered, dst=0)
            if not is_main_process():
                return None, None, None
            inc = np.concatenate([g[0] for g in gathered])
            vgg = np.concatenate([g[1] for g in gathered])

        from cleanfid.fid import frechet_distance
        fid = float(frechet_distance(np.mean(inc, axis=0), np.cov(inc, rowvar=False),
                                     self.mu_real, self.sigma_real))
        with torch.inference_mode():
            radii = distances2radii(compute_pairwise_distances(vgg), k=self.k)
            fake = Manifold(vgg, radii)
            real = self.ipr.manifold_ref
            precision = compute_metric(real, fake.features, 'computing precision...')
            recall = compute_metric(fake, real.features, 'computing recall...')
        return fid, float(precision), float(recall)


class RefStatsFID:
    """In-memory FID against precomputed reference Inception statistics (no real images needed).

    The reference mu / sigma (e.g. evaluation/VIRTUAL_imagenet256_labeled.npz, the ADM ImageNet-256
    batch) are read once. Generated samples go through the pytorch-fid port of the TF Inception
    graph that produced those stats (helpers/fid_score.py), so the two sides are comparable.
    Precision / recall need real-image features and are returned as NaN.
    """
    def __init__(self, ref_npz, device, inception_weights=None, batch_size=50):
        from helpers.fid_score import get_inception_model, load_reference_stats
        self.device = device
        self.batch_size = batch_size
        self.model = get_inception_model(device, inception_weights)
        self.mu_ref, self.sigma_ref = load_reference_stats(ref_npz)

    def score(self, local_imgs):
        """local_imgs: this rank's (n, H, W, 3) uint8 samples. Features are extracted on every rank
        and gathered to rank 0. Returns (fid, nan, nan) on rank 0, Nones elsewhere."""
        from helpers.fid_score import compute_stats, frechet_distance, inception_features
        feats = inception_features(local_imgs, self.model, self.device, self.batch_size).numpy()
        if get_world_size() > 1:
            gathered = [None] * get_world_size() if is_main_process() else None
            dist.gather_object(feats, gathered, dst=0)
            if not is_main_process():
                return None, None, None
            feats = np.concatenate(gathered)
        mu, sigma = compute_stats(feats)
        return float(frechet_distance(mu, sigma, self.mu_ref, self.sigma_ref)), float('nan'), float('nan')

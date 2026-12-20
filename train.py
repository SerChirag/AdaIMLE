import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import time
import math
from contextlib import nullcontext

import comet_ml  # noqa: F401 -- must be imported before torch; set_up_comet does the real work
import imageio
import torch
import torch.nn as nn
from cleanfid import fid
from torch.utils.data import TensorDataset
import torch.nn.functional as F
from models import IMLE
import numpy as np
from data import set_up_data
from helpers.train_helpers import (configure_runtime_performance, load_imle, load_opt, load_sampler_state, save_model, set_up_comet, set_up_hyperparams, update_ema, set_seed)
from helpers.utils import init_distributed_mode, is_main_process, get_world_size, get_rank, safe_barrier
from sampler import Sampler
from helpers.mae_mmd import MAEMMD, MAEGlobalMMD, LatentGlobalMMD
from helpers.autoencoder import decode_latents_to_images
from visual.interpolate import random_interp
from visual.utils import (generate_and_save, generate_and_save_smart,
                          compute_fid_smart, compute_fid_smart_roundtrip,
                          generate_and_save_smart_roundtrip,
                          generate_and_save_per_class_roundtrip,
                          generate_for_NN, generate_visualization,
                          get_sample_for_visualization, generate_in_memory)
from helpers.improved_precision_recall import compute_prec_recall
from helpers.inmemory_metrics import InMemoryMetrics, RefStatsFID
from torch import autocast
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.multiprocessing as mp
import datetime
import os
import torch.distributed as dist

def isValid(num):
    return not num != num

def cleanup():
    dist.destroy_process_group()

def _host_rss_gb():
    """Resident host memory of this process in GB (VmRSS from /proc), or NaN if unavailable."""
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1e6  # kB -> GB
    except OSError:
        pass
    return float('nan')

def print_seed(device):
    cpu_seed = torch.initial_seed()
    cuda_seed = torch.cuda.initial_seed()
    print(f"Device {device} CPU seed = {cpu_seed}, GPU seed = {cuda_seed} \n")

def training_step_imle(H, targets_bchw, latents, labels, imle, sampler, scaler, weights=None, mmd=None, gmmd=None):
    """One forward/backward. ``weights`` (B,), used with --reverse_imle: per-pair loss weights; the two returned
    (unweighted) losses are then per-pair vectors instead of batch means. ``mmd`` = (MAEMMD, noise, labels, real
    latents), used with --mmd_coef: those samples are generated in the same forward as the pairs (so DDP sees one
    forward / backward) and add mmd_coef x MMD^2; the third return value is then MAEMMD.loss's stats, else None.
    ``gmmd`` = (MAEGlobalMMD, noise, random labels, real latents), used with --mmd_global_coef: likewise, adding
    mmd_global_coef x the global MMD^2; the fourth return value is then its stats, else None."""
    loss_fn = sampler.calc_loss
    per_pair = weights is not None
    reduce = (lambda v: (v * weights).mean()) if per_pair else (lambda v: v)
    mmd_stats = gmmd_stats = None
    extra = [e for e in (mmd, gmmd) if e is not None]

    # torch.autograd.set_detect_anomaly(True)  # Enable anomaly detection
    with autocast(device_type='cuda', dtype=H.amp_dtype_torch):
        if extra:   # MMD samples ride along in the same generator forward, after the pairs
            n_pairs = latents.shape[0]
            px_all = imle(torch.cat([latents] + [e[1] for e in extra]), torch.cat([labels] + [e[2] for e in extra]),
                          train=True)
            outs = px_all[-1][n_pairs:].split([e[1].shape[0] for e in extra])
            mmd_out = outs[0] if mmd is not None else None
            gmmd_out = outs[-1] if gmmd is not None else None
            px_z = [p[:n_pairs] for p in px_all]
        else:
            px_z = imle(latents, labels, train=True)
        loss = loss_fn(px_z[-1], targets_bchw, per_sample=per_pair)
        loss_measure = loss.detach().clone()
        loss = reduce(loss)
        num_resolutions = 1

        if(H.use_multi_res):

            for i in range(len(px_z)-1):
                px_z_scale = px_z[i]
                # Skip unprojected low-res taps (Identity, res < 8): their channel
                # count is `width`, not image_channels, so they can't be scored
                # against the target. Previously this loop hardcoded range(2, ...)
                # assuming exactly two sub-8 stages; the channel guard makes it
                # correct for any pyramid, including ones that drop res 1 / 4.
                if px_z_scale.shape[1] != targets_bchw.shape[1]:
                    continue

                targets_scale = F.interpolate(targets_bchw, size=(px_z_scale.shape[2], px_z_scale.shape[3]),
                                              antialias=True, mode='bicubic', align_corners=H.align_corners)
                

                loss_scale = loss_fn(px_z_scale, targets_scale)

                loss.add_(loss_scale)
                num_resolutions += 1

    # 'sum' (default): every resolution contributes at full weight.
    # 'mean': average over resolutions, so the objective is invariant to how
    # many pyramid levels the decoder exposes.
    if getattr(H, 'multi_res_reduce', 'mean') == 'mean':
        loss = loss / num_resolutions

    # Weight on the latent-space term itself, so it can be traded off against the
    # perceptual term below. `loss_measure` is captured unweighted above, which keeps
    # the logged mean_loss comparable across different --latent_loss_coef settings.
    latent_coef = getattr(H, 'latent_loss_coef', 1.0)
    if latent_coef != 1.0:
        loss = loss * latent_coef

    # Perceptual term on the full-resolution output only, in decoder space: LPIPS-VGG or
    # spatial DINOv2 (one or the other). Kept outside the autocast block: it decodes through
    # the frozen VAE and runs the perceptual net, both in fp32.
    perc_measure = torch.zeros((), device=loss.device)
    if H.lpips_coef > 0.0:
        lpips_loss = sampler.calc_lpips_loss(px_z[-1], targets_bchw)
        perc_measure = lpips_loss.detach().clone()
        loss = loss.float() + H.lpips_coef * lpips_loss
    elif H.dino_coef > 0.0:
        dino_loss = sampler.calc_dino_loss(px_z[-1], targets_bchw)
        perc_measure = dino_loss.detach().clone()
        loss = loss.float() + H.dino_coef * dino_loss
    elif H.mae_coef > 0.0:
        mae_res = {int(r) for r in str(H.mae_res).split(',')}
        full_res = targets_bchw.shape[-1]
        mae_loss = torch.zeros((), device=loss.device)
        if full_res in mae_res:
            mae_loss = sampler.calc_mae_loss(px_z[-1], targets_bchw, per_sample=per_pair)
        perc_measure = mae_loss.detach().clone()   # logged mean_mae: full-res tap only, comparable across --mae_res
        # Lower-res taps: the tap and its downsampled target (as in the multi-res L2 above) are both
        # upsampled back to the MAE's input size, so they blur alike and a match still scores 0.
        for px_z_scale in px_z[:-1]:
            res = px_z_scale.shape[-1]
            if res not in mae_res or px_z_scale.shape[1] != targets_bchw.shape[1]:
                continue
            targets_scale = F.interpolate(targets_bchw, size=(res, res), antialias=True,
                                          mode='bicubic', align_corners=H.align_corners)
            up = lambda t: F.interpolate(t, size=(full_res, full_res), mode='bicubic', align_corners=H.align_corners)
            mae_loss = mae_loss + sampler.calc_mae_loss(up(px_z_scale.float()), up(targets_scale), per_sample=per_pair)
        loss = loss.float() + H.mae_coef * reduce(mae_loss)

    if mmd is not None:
        mmd_loss, mmd_stats = mmd[0].loss(mmd_out, mmd[3])
        loss = loss.float() + H.mmd_coef * mmd_loss
    if gmmd is not None:
        gmmd_loss, gmmd_stats = gmmd[0].loss(gmmd_out, gmmd[3])
        loss = loss.float() + H.mmd_global_coef * gmmd_loss

    loss = loss / (H.accumulation_steps)

    scaler.scale(loss).backward()
    return loss_measure.detach(), perc_measure.detach(), mmd_stats, gmmd_stats

def train_loop_imle(H, data_train, data_valid, preprocess_fn, imle, ema_imle, logprint, experiment=None, autoencoder=None):
    optimizer, scheduler, scaler, best_fid, iterate, starting_epoch = load_opt(H, imle, logprint)

    H.ema_rate = torch.as_tensor(H.ema_rate)

    train_len = len(data_train)

    sampler = Sampler(H, train_len, preprocess_fn, autoencoder=autoencoder)
    safe_barrier()
    device = torch.device("cuda", torch.cuda.current_device())

    load_sampler_state(H, sampler, logprint)

    epoch = starting_epoch
    sampler.init_projection(data_train)

    mmd = None
    if getattr(H, 'mmd_coef', 0.0) > 0.0:   # class-wise MMD regularizer, sharing the paired loss's frozen MAE
        mae_mod = getattr(sampler.mae_net, '_orig_mod', sampler.mae_net).mae
        mmd = MAEMMD(H, mae_mod, sampler._dataset_proj_gpu, sampler.class_ranges, device, logprint)
    gmmd = None
    if getattr(H, 'mmd_global_coef', 0.0) > 0.0:   # global MMD on image-level MAE features (shares the compiled MAE)
        mae_mod = getattr(sampler.mae_net, '_orig_mod', sampler.mae_net).mae
        gmmd_cls = LatentGlobalMMD if getattr(H, 'mmd_global_space', 'mae') == 'latent' else MAEGlobalMMD
        gmmd = gmmd_cls(H, mae_mod, sampler._dataset_proj_gpu, sampler.class_ranges, device, logprint,
                            feat=mmd.feat if mmd is not None else None)

    safe_barrier()
    if H.num_classes > 0:
        # One image per class, evenly strided so all classes are represented.
        # Dataset is sorted by class, so striding by (N // num_images_visualize) gives class diversity.
        n_total = train_len
        stride = max(1, n_total // H.num_images_visualize)
        viz_indices = list(range(0, stride * H.num_images_visualize, stride))[:H.num_images_visualize]
        viz_indices_tensor = torch.tensor(viz_indices, dtype=torch.long)
        viz_subset = torch.utils.data.Subset(data_train, viz_indices)
        viz_batch_original, _ = get_sample_for_visualization(viz_subset, preprocess_fn, H.num_images_visualize, H.dataset)
    else:
        viz_indices_tensor = torch.arange(H.num_images_visualize, dtype=torch.long)
        viz_batch_original, _ = get_sample_for_visualization(data_train, preprocess_fn, H.num_images_visualize, H.dataset)
    if H.dataset == 'imagenet_latents':  # no pixels: decode the stored latents for the "original" row
        px = decode_latents_to_images(autoencoder, viz_batch_original.to(device).float())
        viz_batch_original = ((px.permute(0, 2, 3, 1) + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu()

    # Pixels are needed only by init_projection (which encodes them to VAE latents) and by
    # the fixed visualization subset built above. Training targets come from
    # sampler._dataset_proj_gpu and nothing reads pixels again, so drop the image tensor --
    # for FFHQ-256 that is ~14 GB of host RAM held for the whole run. A zero-width stand-in
    # keeps len(data_train) and the tensor-tuple shape valid; H.labels holds its own
    # reference to the label tensor, so labels are unaffected.
    if isinstance(data_train, TensorDataset) and len(data_train.tensors) > 0:
        placeholder = torch.empty(train_len, 0, dtype=data_train.tensors[0].dtype)
        data_train.tensors = (placeholder,) + tuple(data_train.tensors[1:])

    latent_for_visualization = []

    if(is_main_process()):
        # Fixed seed so the same noise vectors are used across epochs and restarts.
        _viz_gen = torch.Generator().manual_seed(42)
        latent_for_visualization = torch.randn(H.num_rows_visualize, H.num_images_visualize, H.latent_dim,
                                               generator=_viz_gen).to(device)
    
    mean_loss = float('inf')
    metrics = {
        'mean_loss': mean_loss
    }

    # Every per-step input is an index lookup: targets from sampler._dataset_proj_gpu,
    # latents from sampler.selected_latents, labels from H.labels. The only thing the
    # DataLoader ever contributed was the index stream -- it also collated, pinned and
    # shipped a batch of full-resolution pixels through shared memory every step, which
    # the training loop discarded. Iterate the index permutation directly instead.
    #
    # This reproduces DistributedSampler(shuffle=True, seed=H.seed).set_epoch(e) exactly
    # (same permutation, same wrap-around padding, same rank stride) so batch composition
    # and step count per rank are unchanged -- the latter matters for DDP, where a rank
    # running a different number of steps would hang at the gradient all-reduce.
    labels_gpu = H.labels.to(device) if (H.num_classes > 0 and H.labels is not None) else None

    def epoch_index_batches(ep, n_pairs):
        padded_len = math.ceil(n_pairs / H.world_size) * H.world_size
        g = torch.Generator()
        g.manual_seed(H.seed + ep)
        order = torch.randperm(n_pairs, generator=g)
        pad = padded_len - n_pairs
        if pad > 0:
            order = torch.cat([order, order.repeat(math.ceil(pad / n_pairs))[:pad]])
        rank_order = order[H.local_rank:padded_len:H.world_size]
        for start in range(0, rank_order.numel(), H.n_batch):
            yield rank_order[start:start + H.n_batch]

    force_initial_resample = True  # Track the last epoch when resampling was done.
    mem_metrics = None  # InMemoryMetrics, built at the first FID pass (real-image features cached)

    def optimizer_step():
        """Unscales, clips, steps the optimizer and scheduler, then updates the EMA weights."""
        scaler.unscale_(optimizer)  # Unscale gradients before clipping
        torch.nn.utils.clip_grad_norm_(imle.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        imle.zero_grad(set_to_none=True)
        update_ema(imle.module, ema_imle, H.ema_rate)


    while (epoch < H.num_epochs):
        # Update the IMLE force resampling every imle_force_resample epochs.
        if (epoch % H.imle_force_resample == 0) or (force_initial_resample):
            sampler.imle_sample_force(imle)
            force_initial_resample = False


        if (epoch % H.viz_freq == 0 and is_main_process()):
            latents = sampler.selected_latents[viz_indices_tensor]
            with torch.inference_mode():
                imle.eval()
                vis_labels = H.labels[viz_indices_tensor].to(device) if H.num_classes > 0 else None
                generate_for_NN(sampler, viz_batch_original, latents,
                                viz_batch_original.shape, imle,
                                f'{H.save_dir}/NN-samples_{epoch}-imle.png', logprint,
                                condition=vis_labels)
                imle.train()
        # Resolve the projection table once per epoch. Ranks where the sampler keeps no
        # GPU copy (unconditional, non-main) otherwise re-uploaded the entire table on
        # every step. imle_sample_force may reassign it, so re-read after the resample.
        proj_table = sampler._dataset_proj_gpu
        if proj_table is None:
            proj_table = sampler.dataset_proj_torch.to(device, non_blocking=True)

        if(is_main_process()):
            start_time = time.time()

        epoch_loss_sum = torch.zeros((), device=device)  # Accumulate on device to avoid per-step host syncs.
        epoch_perc_sum = torch.zeros((), device=device)
        epoch_iter_count = 0
        accum_counter = 0
        imle.zero_grad(set_to_none=True)

        # Pairs of this epoch. Pair i < train_len is the forward match of real image i. With --reverse_imle the
        # (latent, nearest real) reverse pairs follow, shuffled into the same batches and weighted by reverse_imle_coef.
        pair_latents, pair_targets, n_pairs = sampler.selected_latents, None, train_len
        if sampler.reverse_imle:
            pair_latents = torch.cat([sampler.selected_latents, sampler.rev_latents])
            pair_targets = torch.cat([torch.arange(train_len), sampler.rev_targets])
            n_pairs = len(pair_targets)
            pair_sums = torch.zeros(2, 3, device=device)  # rows forward / reverse: [latent loss, perceptual loss, pairs]

        if mmd is not None:
            mmd_sum = torch.zeros(1 + 2 * len(mmd.bws), len(mmd.keys), device=device)   # MAEMMD.loss's stats rows
        if gmmd is not None:
            gmmd_sum = torch.zeros(2, len(gmmd.keys), device=device)

        for step_in_epoch, indices in enumerate(epoch_index_batches(epoch, n_pairs)):
            weights = None
            if pair_targets is None:
                idx_gpu = indices.to(device, non_blocking=True)
            else:
                idx_gpu = pair_targets.index_select(0, indices).to(device, non_blocking=True)
                is_rev = (indices >= train_len).to(device, non_blocking=True)
                weights = torch.where(is_rev, float(H.reverse_imle_coef), 1.0)
            labels = labels_gpu.index_select(0, idx_gpu) if labels_gpu is not None else None
            latents = pair_latents.index_select(0, indices).to(device, non_blocking=True)
            flat_target = proj_table.index_select(0, idx_gpu)
            target_bchw = flat_target.view(
                flat_target.shape[0],
                H.image_channels,
                H.latent_spatial_size,
                H.latent_spatial_size,
            ).contiguous(memory_format=torch.channels_last)

            should_sync_grads = ((accum_counter + 1) % H.accumulation_steps == 0)
            grad_sync_context = nullcontext() if should_sync_grads or not hasattr(imle, 'no_sync') else imle.no_sync()
            mmd_in = (mmd, *mmd.step_inputs(epoch, step_in_epoch)) if mmd is not None else None
            gmmd_in = (gmmd, *gmmd.step_inputs()) if gmmd is not None else None
            with grad_sync_context:
                loss, perc_loss, mmd_stats, gmmd_stats = training_step_imle(
                    H, target_bchw, latents, labels, imle, sampler, scaler, weights=weights, mmd=mmd_in, gmmd=gmmd_in)
            if mmd_stats is not None:
                mmd_sum.add_(mmd_stats)
            if gmmd_stats is not None:
                gmmd_sum.add_(gmmd_stats)

            if weights is not None:
                per_pair = torch.stack([loss.float(), perc_loss.float().expand_as(loss), torch.ones_like(loss).float()], dim=1)
                pair_sums.index_add_(0, is_rev.long(), per_pair)
                loss, perc_loss = loss.mean(), perc_loss.mean()
            epoch_loss_sum.add_(loss)
            epoch_perc_sum.add_(perc_loss)
            epoch_iter_count += 1

            accum_counter += 1

            # When we have accumulated enough mini-batches, perform the step.
            if accum_counter % H.accumulation_steps == 0:
                optimizer_step()

            if iterate % H.iters_per_images == 0:
                if(is_main_process()):
                    imle.eval()
                    with torch.inference_mode():
                        if H.num_classes > 0:
                            vis_row_labels = [H.labels[viz_indices_tensor].to(device)] * 2 + [
                                torch.full((H.num_images_visualize,), i % H.num_classes, dtype=torch.long, device=device)
                                for i in range(H.num_rows_visualize)
                            ]
                        else:
                            vis_row_labels = None
                        generate_visualization(H, sampler, viz_batch_original,
                                                sampler.selected_latents[viz_indices_tensor],
                                                sampler.last_selected_latents[viz_indices_tensor],
                                                latent_for_visualization,
                                                viz_batch_original.shape, imle,
                                                f'{H.save_dir}/samples-{iterate}.png', logprint, experiment,
                                                latent_labels=vis_row_labels)
                    imle.train()
            iterate += 1
            
            

            
            if iterate % H.iters_per_ckpt == 0:
                safe_barrier()
                if is_main_process():
                    fp = os.path.join(H.save_dir, f'iter-{iterate}')
                    logprint(f'Saving model@ {iterate} to {fp}')
                    save_model(fp, imle, ema_imle, optimizer, scheduler, scaler, H, sampler=sampler)
                safe_barrier()
        
        if accum_counter % H.accumulation_steps != 0:
            optimizer_step()

        epoch_loss_tensor = epoch_loss_sum
        dist.all_reduce(epoch_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(epoch_perc_sum, op=dist.ReduceOp.SUM)
        total_batches_tensor = torch.tensor(epoch_iter_count, device=device)
        dist.all_reduce(total_batches_tensor, op=dist.ReduceOp.SUM)

        total_batches = total_batches_tensor.item()
        mean_loss = epoch_loss_tensor.item() / total_batches
        mean_perc = epoch_perc_sum.item() / total_batches
        rev_metrics = {}
        if sampler.reverse_imle:  # mean_loss / mean_mae stay forward-only, comparable with runs without reverse pairs
            dist.all_reduce(pair_sums, op=dist.ReduceOp.SUM)
            (f_lat, f_perc, f_n), (r_lat, r_perc, r_n) = pair_sums.tolist()
            mean_loss, mean_perc = f_lat / f_n, f_perc / f_n
            rev_metrics = {'rev_loss': r_lat / max(r_n, 1), 'rev_mae': r_perc / max(r_n, 1), **sampler.rev_metrics}

        base_model = imle.module if hasattr(imle, 'module') else imle
        class_emb_norm = base_model.decoder.class_embedding.weight.norm(dim=1).mean().item() if hasattr(base_model.decoder, 'class_embedding') else 0.0
        metrics = {
            'mean_loss': mean_loss,
            'curr_lr': optimizer.param_groups[0]['lr'],
            'unique_indices': sampler.unique_indices,
            'class_emb_norm': class_emb_norm,
            'host_rss_gb': _host_rss_gb(),  # host RAM of this process: watch for steady growth (OOM kills)
            'gpu_peak_gb': torch.cuda.max_memory_allocated() / 1e9,  # peak GPU allocation so far on this rank
        }
        if H.lpips_coef > 0.0:
            metrics['mean_lpips'] = mean_perc
        elif H.dino_coef > 0.0:
            metrics['mean_dino'] = mean_perc
        elif H.mae_coef > 0.0:
            metrics['mean_mae'] = mean_perc
        metrics.update(rev_metrics)
        if mmd is not None:   # collective
            metrics.update(mmd.epoch_metrics(mmd_sum, epoch_iter_count))
        if gmmd is not None:  # collective
            metrics.update(gmmd.epoch_metrics(gmmd_sum, epoch_iter_count))
        if sampler.use_rs_imle:
            metrics['rs_reject_pct'] = sampler.rs_reject_pct
        if getattr(base_model.decoder, 'out_conv', None) is not None:   # --dit_out_conv: distance from the identity init
            with torch.no_grad():
                wc = base_model.decoder.out_conv.weight.float().clone()
                wc[torch.arange(wc.shape[0]), torch.arange(wc.shape[0]), 1, 1] -= 1.0
                metrics['out_conv_dev'] = wc.norm().item()
                metrics['out_conv_bias'] = base_model.decoder.out_conv.bias.float().norm().item()

        if (epoch > 0 and epoch % H.fid_freq == 0):
            n_fid = min(H.fid_n_samples, train_len * H.fid_factor)
            in_memory = H.fid_in_memory and H.autoencoder_decode_for_metrics
            fid_model = ema_imle if H.fid_use_ema else imle
            if in_memory:
                # No PNGs: same samples and preprocessing as the folder path, scored from RAM.
                if mem_metrics is None:
                    if H.fid_reference == 'npz':
                        mem_metrics = RefStatsFID(H.fid_ref_npz, device,
                                                  getattr(H, 'fid_inception_weights', '') or None)
                    else:
                        mem_metrics = InMemoryMetrics(f'{H.data_root}/img', device)
                mem_scores = mem_metrics.score(generate_in_memory(H, fid_model, sampler, n_fid))
            else:
                generate_and_save(H, fid_model, sampler, n_fid)
            safe_barrier()
            if(is_main_process()):
                if not H.autoencoder_decode_for_metrics:
                    metrics.update({'fid': float('nan'), 'best_fid': best_fid, 'precision': float('nan'), 'recall': float('nan')})
                else:
                    if in_memory:
                        cur_fid, precision, recall = mem_scores
                    else:
                        cur_fid = fid.compute_fid(f'{H.data_root}/img', f'{H.save_dir}/fid/', verbose=False, use_dataparallel=False, num_workers=0, device=device)
                        precision, recall = compute_prec_recall(f'{H.data_root}/img', f'{H.save_dir}/fid/')
                    if cur_fid < best_fid:
                        best_fid = cur_fid

                    metrics.update({'fid': cur_fid, 'best_fid': best_fid, 'precision': precision, 'recall': recall})

                    if cur_fid == best_fid:
                        fp = os.path.join(H.save_dir, 'best_fid')
                        logprint(f'Saving model best fid {best_fid} @ {iterate} to {fp}')
                        logprint(model=H.desc, type='train_loss', epoch=epoch, step=iterate, **metrics)
                        save_model(fp, imle, ema_imle, optimizer, scheduler, scaler, H, sampler=sampler)

            safe_barrier()

        if(is_main_process()):
            print(f'Epoch {epoch} took {time.time() - start_time} seconds')

            if epoch % 5 == 0:
                logprint(model=H.desc, type='train_loss', epoch=epoch, step=iterate, **metrics)


        if (epoch % H.viz_freq == 0 and is_main_process()):
            imle.eval()
            with torch.inference_mode():
                if H.num_classes > 0:
                    vis_row_labels = [H.labels[viz_indices_tensor].to(device)] * 2 + [
                        torch.full((H.num_images_visualize,), i % H.num_classes, dtype=torch.long, device=device)
                        for i in range(H.num_rows_visualize)
                    ]
                else:
                    vis_row_labels = None
                generate_visualization(H, sampler, viz_batch_original,
                                        sampler.selected_latents[viz_indices_tensor],
                                        sampler.last_selected_latents[viz_indices_tensor],
                                        latent_for_visualization,
                                        viz_batch_original.shape, imle,
                                        f'{H.save_dir}/latest.png', logprint, experiment,
                                        latent_labels=vis_row_labels)
            imle.train()

        if (epoch % 5 == 0 and experiment is not None and is_main_process()):
            experiment.log_metrics(metrics, epoch=epoch, step=iterate)
        
        if epoch % H.epoch_per_save == 0 and isValid(mean_loss):
            safe_barrier()
            if is_main_process():
                fp = os.path.join(H.save_dir, 'latest')
                logprint(f'Saving latest model@ {iterate} to {fp}')
                save_model(fp, imle, ema_imle, optimizer, scheduler, scaler, H, sampler=sampler)
            safe_barrier()
        epoch += 1
    
    if is_main_process():
        print("Training complete. Saving final model.")
        fp = os.path.join(H.save_dir, 'final')
        logprint(f'Saving final model@ {iterate} to {fp}')
        # Wait for the (daemon) save thread: the process exits right after, which would cut the files short.
        save_model(fp, imle, ema_imle, optimizer, scheduler, scaler, H, sampler=sampler).join()
    safe_barrier()

def main():
    init_distributed_mode()
    
    H, logprint = set_up_hyperparams()
    configure_runtime_performance(H, logprint)
    H.search_type = 'l2'
    if H.l2_coef == 0.0:
        H.l2_coef = 1.0
    H, data_train, data_valid_or_test, preprocess_fn, autoencoder = set_up_data(H)

    H.world_size = get_world_size()
    H.local_rank = get_rank()
    # imle, ema_imle = load_imle(H, logprint)

    experiment = None
    if(is_main_process()):
        print(H)
        experiment = set_up_comet(H, logprint)

        os.makedirs(f'{H.save_dir}/fid', exist_ok=True)

    safe_barrier()
    if(is_main_process()):
        logprint('training model', H.desc, 'on', H.dataset)

    imle, ema_imle = load_imle(H, logprint)

    if(is_main_process()):
        num_params = sum(p.numel() for p in imle.parameters())
        print("Number of parameters in IMLE: ", num_params)
        logprint("Number of parameters in IMLE: ", num_params)
        H.num_params = num_params
        if(experiment is not None):
            experiment.log_parameter("num_params", num_params)

    if(H.mode == 'train'):
        train_loop_imle(H, data_train, data_valid_or_test, preprocess_fn, imle, ema_imle, logprint, experiment, autoencoder=autoencoder)

    elif H.mode == 'eval_fid':
        sampler = Sampler(H, len(data_train), preprocess_fn, autoencoder=autoencoder)
        # generate_and_save(H, imle, sampler, 5000)
        safe_barrier()        
        if(is_main_process()):
            print("Generating samples for FID")

        imle.eval()
        generate_and_save(H, imle, sampler, 50000)
        safe_barrier()        # if(is_main_process()):
            
        #     cur_fid = fid.compute_fid(f'{H.data_root}/img', f'{H.save_dir}/fid/', verbose=False)
        #     print("FID: ", cur_fid)

    elif H.mode == 'eval_fid_smart':
        sampler = Sampler(H, len(data_train), preprocess_fn, autoencoder=autoencoder)
        safe_barrier()
        if(is_main_process()):
            print(f"Generating samples for FID with rejection (threshold={H.reject_threshold}, "
                  f"patch_size={H.reject_patch_size}, max_attempts={H.reject_max_attempts})")

        imle.eval()
        fid = compute_fid_smart(H, imle, sampler, 50000)
        safe_barrier()
        if(is_main_process()):
            print(f"FID: {fid}")

    elif H.mode == 'eval_fid_smart_roundtrip':
        sampler = Sampler(H, len(data_train), preprocess_fn, autoencoder=autoencoder)
        safe_barrier()
        if(is_main_process()):
            n_over = math.ceil(H.roundtrip_target / H.roundtrip_keep_frac)
            print(f"Generating {n_over} samples, keeping best {H.roundtrip_target} "
                  f"by round-trip {H.roundtrip_metric} (keep_frac={H.roundtrip_keep_frac})")

        imle.eval()
        fid = compute_fid_smart_roundtrip(H, imle, sampler, H.roundtrip_target)
        safe_barrier()
        if(is_main_process()):
            print(f"FID: {fid}")

    elif H.mode == 'generate_smart_roundtrip':
        sampler = Sampler(H, len(data_train), preprocess_fn, autoencoder=autoencoder)
        safe_barrier()
        if(is_main_process()):
            print(f"Generating and saving {H.roundtrip_target} samples, rejecting round-trip "
                  f"{H.roundtrip_metric} > {H.roundtrip_reject_threshold} "
                  f"(max_oversample={H.roundtrip_max_oversample})")

        imle.eval()
        generate_and_save_smart_roundtrip(H, imle, sampler, H.roundtrip_target,
                                          subdir=H.roundtrip_save_subdir)
        safe_barrier()

    elif H.mode == 'generate_per_class_roundtrip':
        sampler = Sampler(H, len(data_train), preprocess_fn, autoencoder=autoencoder)
        safe_barrier()
        if(is_main_process()):
            n_cls = len(H.per_class_classes) if H.per_class_classes else H.num_classes
            print(f"Generating {H.per_class_count} samples for each of {n_cls} classes, "
                  f"rejecting round-trip {H.roundtrip_metric} > {H.roundtrip_reject_threshold}")

        imle.eval()
        generate_and_save_per_class_roundtrip(H, imle, sampler,
                                              subdir=H.roundtrip_save_subdir)
        safe_barrier()

    elif H.mode == 'interpolate':
        if(is_main_process()):
            print("Generating interpolations")
            os.makedirs(f'{H.save_dir}/interp', exist_ok=True)

        imle.eval()
        with torch.inference_mode():
            sampler = Sampler(H, len(data_train), preprocess_fn)
            safe_barrier()
            rank = get_rank()
            world_size = get_world_size()
            for i in range(rank,H.num_images_to_generate, world_size):
                random_interp(H, sampler, (0, 256, 256, 3), imle, f'{H.save_dir}/interp/{i}.png', logprint)
                
    cleanup()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

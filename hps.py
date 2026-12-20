import os
from distutils.util import strtobool

HPARAMS_REGISTRY = {}


class Hyperparams(dict):
    def __getattr__(self, attr):
        try:
            return self[attr]
        except KeyError:
            return None

    def __setattr__(self, attr, value):
        self[attr] = value

cifar10 = Hyperparams()
cifar10.width = 768
cifar10.lr = 0.0002
cifar10.wd = 0.01
cifar10.dec_blocks = "1x1,4m1,4x2,8m4,8x5,16m8,16x5,32m16,32x5"
cifar10.dataset = 'cifar10'
cifar10.n_batch = 196
cifar10.imle_batch = 32 
cifar10.ema_rate = 0.9999
cifar10.l2_search_downsample = 1.0
cifar10.multi_res_scales = '16,20,24,28'
cifar10.convnext_expansion = 4
HPARAMS_REGISTRY['cifar10'] = cifar10

imagenet32 = Hyperparams()
imagenet32.width = 512
imagenet32.lr = 0.0002
imagenet32.wd = 0.01
imagenet32.dec_blocks = "1x1,4m1,4x8,8m4,8x16,16m8,16x16,32m16,32x21"
imagenet32.dataset = 'imagenet32'
imagenet32.n_batch = 32
imagenet32.imle_batch = 32
imagenet32.ema_rate = 0.9999
imagenet32.l2_search_downsample = 1.0
imagenet32.multi_res_scales = '8,12,16,24,28'
imagenet32.convnext_expansion = 6
HPARAMS_REGISTRY['imagenet32'] = imagenet32


imagenet_folder = Hyperparams()
imagenet_folder.width = 512
imagenet_folder.lr = 0.0002
imagenet_folder.wd = 0.01
imagenet_folder.dec_blocks = "1x1,4m1,4x2,8m4,8x4,16m8,16x4,32m16,32x7"
imagenet_folder.dataset = 'imagenet_folder'
imagenet_folder.n_batch = 32
imagenet_folder.imle_batch = 1024
imagenet_folder.ema_rate = 0.9999
imagenet_folder.l2_search_downsample = 1.0
imagenet_folder.multi_res_scales = '8,12,16,24,28'
imagenet_folder.convnext_expansion = 4
imagenet_folder.num_classes = 1000
imagenet_folder.pool_size_per_class = 0  # derive from force_factor: ceil(force_factor * per_class_n)
imagenet_folder.imle_db_topk = 20
HPARAMS_REGISTRY['imagenet_folder'] = imagenet_folder

# Same as imagenet_folder, but trains from precomputed VAE latents only (no images).
# --data_root is the latent .pt from make_latent_subset_cache.py; labels come from <stem>.labels.pt.
imagenet_latents = Hyperparams(imagenet_folder)
imagenet_latents.dataset = 'imagenet_latents'
imagenet_latents.fid_reference = 'npz'  # no real images: FID against --fid_ref_npz stats
HPARAMS_REGISTRY['imagenet_latents'] = imagenet_latents

stl10 = Hyperparams()
stl10.width = 384
stl10.lr = 0.0002
stl10.wd = 0.01
stl10.dec_blocks = "1x2,4m1,4x3,8m4,8x7,16m8,16x15,32m16,32x31,64m32,64x12"
# stl10.dec_blocks = "1x1,4m1,4x8,8m4,8x10,16m8,16x10,32m16,32x10,64m32,64x10"
stl10.dataset = 'stl10'
stl10.n_batch = 8
stl10.imle_batch = 32 
stl10.ema_rate = 0.9999
stl10.multi_res_scales = '16,32,48'
stl10.convnext_expansion = 4
HPARAMS_REGISTRY['stl10'] = stl10

lsun = Hyperparams()
lsun.width = 384
lsun.lr = 0.0002
lsun.wd = 0.01
lsun.dec_blocks = '1x4,4m1,4x4,8m4,8x4,16m8,16x3,32m16,32x2,64m32,64x2,128m64,128x2,256m128'
# lsun.dec_blocks = '1x2,4m1,4x3,8m4,8x4,16m8,16x9,32m16,32x21,64m32,64x13,128m64,128x7,256m128'
lsun.dataset = 'lsun'
lsun.n_batch = 4
lsun.ema_rate = 0.9999
lsun.l2_search_downsample = 0.125
lsun.multi_res_scales = '8,12,16,24,32,48,64,96,128,150,200,230'
HPARAMS_REGISTRY['lsun'] = lsun

fewshot = Hyperparams()
fewshot.width = 384
fewshot.lr = 0.0002
fewshot.wd = 0.01
fewshot.dec_blocks = '1x4,4m1,4x4,8m4,8x4,16m8,16x3,32m16,32x2,64m32,64x2,128m64,128x2,256m128'
# fewshot.dec_blocks = '1x2,4m1,4x3,8m4,8x4,16m8,16x9,32m16,32x21,64m32,64x13,128m64,128x7,256m128'
fewshot.dataset = 'fewshot'
fewshot.n_batch = 4
fewshot.ema_rate = 0.9999
fewshot.multi_res_scales = '8,12,16,24,32,48,64,96,128,150,200,230'
HPARAMS_REGISTRY['fewshot'] = fewshot


fewshot64 = Hyperparams()
fewshot64.width = 384
fewshot64.lr = 0.0002
fewshot64.wd = 0.01
fewshot64.image_size = 64
fewshot64.dec_blocks = '1x2,4m1,4x3,8m4,8x7,16m8,16x8,32m16,32x8,64m32,64x8'
# fewshot.dec_blocks = '1x2,4m1,4x3,8m4,8x4,16m8,16x9,32m16,32x21,64m32,64x13,128m64,128x7,256m128'
fewshot64.dataset = 'fewshot'
fewshot64.n_batch = 8
fewshot64.ema_rate = 0.9999
fewshot64.multi_res_scales = '8,12,16,24,32,48'
HPARAMS_REGISTRY['fewshot64'] = fewshot64

def parse_args_and_update_hparams(H, parser, s=None):
    args = parser.parse_args(s)
    valid_args = set(args.__dict__.keys())
    hparam_sets = [x for x in args.hparam_sets.split(',') if x]
    for hp_set in hparam_sets:
        hps = HPARAMS_REGISTRY[hp_set]
        for k in hps:
            if k not in valid_args:
                raise ValueError(f"{k} not in default args")
        parser.set_defaults(**hps)
    H.update(parser.parse_args(s).__dict__)

    try:
        value = H['multi_res_scales']
        list_value = value.split(',')
        list_value_int = [int(x) for x in list_value]
        H['multi_res_scales'] = list_value_int
    except:
        pass

def add_imle_arguments(parser):
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--save_dir', type=str, default='./saved_models')
    parser.add_argument('--data_root', type=str, default='./datasets/ffhq/')
    parser.add_argument('--desc', type=str, default='train')
    parser.add_argument('--dataset', type=str, default='cifar10')  # path to dataset
    parser.add_argument('--hparam_sets', '--hps', type=str)  # e.g. 'fewshot'
    parser.add_argument('--enc_blocks', type=str, default=None)  # specify encoder blocks, e.g. '1x2,4m1,4x4,8m4,8x5,16m8,16x8,32m16,32x5,64m32,64x4,128m64,128x4,256m128'
    parser.add_argument('--dec_blocks', type=str, default=None)  # specify decoder blocks, e.g. '256x4,128m64,128x4,64m32,64x4,32m16,32x5,16m8,16x8,8m4,8x5,4m1,4x4,1x2'
    parser.add_argument('--arch', type=str, default='convnext', choices=['convnext', 'dit'])  # dit: the classic s27 IMLE DiT (dit_models.py); needs --latent_spatial_size
    parser.add_argument('--dit_model', type=str, default='IMLEDiT-S/2')  # key into dit_models.IMLEDiT_models; s27 is IMLEDiT-S/2
    # Per-run overrides of the --dit_model preset (0 = keep the preset's value), e.g. to match a
    # parameter budget by width (--dit_hidden_size) or by depth (--dit_depth).
    parser.add_argument('--dit_hidden_size', type=int, default=0)  # transformer width; must be divisible by the head count
    parser.add_argument('--dit_depth', type=int, default=0)        # number of main transformer blocks (mixer depth unchanged)
    parser.add_argument('--dit_num_heads', type=int, default=0)    # attention heads; 0 with --dit_hidden_size set -> hidden_size // 64
    parser.add_argument('--width', type=int, default=512)  # width of encoder and decoder convs
    parser.add_argument('--custom_width_str', type=str, default='')  # custom width for each block
    parser.add_argument('--bottleneck_multiple', type=float, default=0.25)  # coefficient width of bottleneck layers, e.g. 0.25 means 1/4 of width

    parser.add_argument('--restore_path', type=str, default=None)  # restore from checkpoint
    parser.add_argument('--restore_ema_path', type=str, default=None)  # restore ema from checkpoint
    parser.add_argument('--restore_log_path', type=str, default=None)  # restore log from checkpoint
    parser.add_argument('--restore_optimizer_path', type=str, default=None)  # restore optimizer from checkpoint
    parser.add_argument('--restore_scheduler_path', type=str, default=None)  # restore optimizer from scheduler
    parser.add_argument('--restore_scaler_path', type=str, default=None)  # restore optimizer from scheduler
    parser.add_argument('--restore_sampler_path', type=str, default=None)  # restore RS-IMLE sampler state from matching checkpoint

    parser.add_argument('--resume', default=False, type=lambda x: bool(strtobool(x)))  # autofill all restore paths + comet key from latest checkpoint in save_dir
    parser.add_argument('--resume_point', type=str, default='latest')  # checkpoint prefix to resume from (e.g. latest, best_fid, iter-50000)

    parser.add_argument('--restore_latent_path', type=str, default=None)  # restore nearest neighbour latent codes from checkpoint
    parser.add_argument('--restore_threshold_path', type=str, default=None)  # restore nearest neighbour thresholds, i.e., \tau_i, from checkpoint
    parser.add_argument('--ema_rate', type=float, default=0.999)  # exponential moving average rate
    parser.add_argument('--warmup_iters', type=float, default=100)  # number of iterations for warmup for scheduler
    parser.add_argument('--lr_eta_min_frac', type=float, default=0.1)  # eta_min for cosine scheduler as fraction of lr
    parser.add_argument('--lr_decay_iters', type=float, default=4000)  # number of iterations for warmup for scheduler
    parser.add_argument('--lr_decay_rate', type=float, default=0.25)  # number of iterations for warmup for scheduler

    parser.add_argument('--mapping_lr_multiplier', type=float, default=1.0)  # weight decay
    parser.add_argument('--mapping_normalization', type=str, default='layernorm', choices=['none', 'rmsnorm', 'layernorm', 'pixelnorm'])  # mapping network normalization type


    parser.add_argument('--compile', default=True, type=lambda x: bool(strtobool(x)))  # whether to use nearest neighbour search
    parser.add_argument('--amp_dtype', type=str, default='auto', choices=['auto', 'fp16', 'bf16'])  # autocast dtype
    parser.add_argument('--cudnn_benchmark', default=True, type=lambda x: bool(strtobool(x)))  # enable cuDNN autotuner
    parser.add_argument('--allow_tf32', default=True, type=lambda x: bool(strtobool(x)))  # allow TF32 on supported CUDA GPUs
    parser.add_argument('--float32_matmul_precision', type=str, default='high', choices=['highest', 'high', 'medium'])  # float32 matmul precision hint
    parser.add_argument('--use_channels_last', default=True, type=lambda x: bool(strtobool(x)))  # use channels_last memory format for conv-heavy models

    parser.add_argument('--lr', type=float, default=0.00015)  # learning rate
    parser.add_argument('--lr2', type=float, default=0.00005)  # learning rate

    parser.add_argument('--wd', type=float, default=0.00)  # weight decay
    parser.add_argument('--use_fused_adamw', default=True, type=lambda x: bool(strtobool(x)))  # use fused AdamW when supported
    parser.add_argument('--num_epochs', type=int, default=10000)  # number of epochs
    parser.add_argument('--n_batch', type=int, default=4)  # batch size
    parser.add_argument('--adam_beta1', type=float, default=0.9)
    parser.add_argument('--adam_beta2', type=float, default=0.9)
    parser.add_argument('--adam_eps', type=float, default=1e-8)
    parser.add_argument('--class_emb_lr_mult', type=float, default=1.0)  # LR multiplier for class embedding (>1 to accelerate embedding norm growth)
    parser.add_argument('--class_emb_init_std', type=float, default=0.4)  # std for class embedding initialization

    parser.add_argument('--iters_per_ckpt', type=int, default=5000)  # number of iterations per checkpoint
    parser.add_argument('--iters_per_save', type=int, default=1000)  # number of iterations per saving the latest models
    parser.add_argument('--epoch_per_save', type=int, default=50)  # number of epochs per saving the latest models
    parser.add_argument('--iters_per_images', type=int, default=1000)  # number of iterations per sample save
    parser.add_argument('--num_images_visualize', type=int, default=10)  # number of images to visualize
    parser.add_argument('--num_rows_visualize', type=int, default=9)  # number of rows to visualize, e.g. 3 means 3x8=24 images

    parser.add_argument('--residual_ratio', type=float, default=-3.0)
    parser.add_argument('--residual_type', type=str, default='convex', choices=['normal', 'convex'])

    parser.add_argument('--accumulation_steps', type=int, default=1)  # accumulation steps

    parser.add_argument('--num_comp_indices', type=int, default=2)  # dci number of components
    parser.add_argument('--num_simp_indices', type=int, default=7)  # dci number of simplices
    parser.add_argument('--imle_db_size', type=int, default=1024)  # imle database size
    parser.add_argument('--imle_factor', type=float, default=0.)  # imle soft-sampling factor -- not used in the paper
    parser.add_argument('--imle_staleness', type=int, default=7)  # imle staleness, i.e., number of iterations to wait before considering the thresholds, tau_i
    parser.add_argument('--imle_batch', type=int, default=32)  # imle batch size used for sampling
    parser.add_argument('--ae_batch', type=int, default=32)  # batch size for autoencoder encode/decode passes
    parser.add_argument('--subset_len', type=int, default=-1)  # subset length for training -- random subset of the dataset. -1 means full dataset
    parser.add_argument('--latent_dim', type=int, default=128)  # latent code dimension
    parser.add_argument('--imle_perturb_coef', type=float, default=0.001)  # imle perturbation coefficient to avoid same latent codes
    parser.add_argument('--lpips_net', type=str, default='vgg')  # lpips network type
    parser.add_argument('--proj_dim', type=int, default=800)  # projection dimension for nearest neighbour search
    parser.add_argument('--proj_proportion', type=int, default=1)  # whether to use projection proportional to the lpips feature dimensions for nearest neighbour search
    parser.add_argument('--latent_loss_coef', type=float, default=1.0,
                         help="Weight on the latent-space reconstruction loss (--loss_type), the term "
                              "that --lpips_coef is traded off against. Pass 0 to train on the "
                              "decoder-space LPIPS term alone.")
    parser.add_argument('--lpips_coef', type=float, default=1.0)  # decoder-space LPIPS loss coefficient; pass 0 to disable (skips the VAE decode + VGG each step)
    parser.add_argument('--lpips_robust_type', type=str, default='none',
                         choices=['none', 'huber', 'mclure', 'welsch', 'cauchy'],
                         help="Saturating transform applied to the per-sample LPIPS distance before "
                              "it's averaged into the loss, so a latent contested between two very "
                              "different real targets isn't pulled toward their perceptual average. "
                              "'none' (default) reproduces the original unbounded LPIPS loss exactly.")
    parser.add_argument('--lpips_loss_scale', type=float, default=0.15,
                         help="Saturation scale for --lpips_robust_type. LPIPS-VGG distances are "
                              "typically O(0.01-0.3), a different range than --loss_scale (tuned for "
                              "raw latent residuals), hence the separate knob. Unused when "
                              "--lpips_robust_type is 'none'.")
    parser.add_argument('--l2_coef', type=float, default=0.1)  # l2 loss coefficient
    parser.add_argument('--dino_coef', type=float, default=0.0,
                        help="Decoder-space spatial DINOv2 loss coefficient (helpers/dino_spatial.py: 1 - cos "
                             "between last-layer patch tokens, averaged over positions). Alternative to "
                             "LPIPS -- use one or the other, e.g. --lpips_coef 0 --dino_coef 1.")
    parser.add_argument('--dino_path', type=str, default='facebook/dinov2-base')  # HF id or local snapshot dir; facebook/dinov2-with-registers-base has cleaner patch maps
    parser.add_argument('--dino_size', type=int, default=224)  # input resolution for --dino_coef; multiple of the patch size (224 for DINOv2/14, 256 for DINOv3/16)
    parser.add_argument('--mae_coef', type=float, default=0.0,
                        help="Latent-space Drifting MAE feature loss coefficient (helpers/mae_feature.py: "
                             "per-feature normalized distance over the latent MAE-ResNet's 85 drift-loss "
                             "features, no decode). Needs sd-vae-ft-mse latents (--autoencoder_type kl "
                             "--autoencoder_name_or_path stabilityai/sd-vae-ft-mse). Alternative to LPIPS/DINO.")
    parser.add_argument('--mae_path', type=str,  # converted checkpoint, looked up next to this file by default
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'latent_mae_weights', 'mae_latent_256.pt'))
    parser.add_argument('--mae_res', type=str, default='32',
                        help="Comma-separated output resolutions that get the --mae_coef term, e.g. '16,32'. "
                             "Lower-res taps are scored like the multi-res L2 (against the bicubic-downsampled "
                             "target), with both upsampled back to the full latent size the MAE was trained on. "
                             "Each tap is added at full --mae_coef weight.")
    parser.add_argument('--mae_loss_type', type=str, default='l2', choices=['l2', 'mclure', 'cauchy'],
                        help="robust kernel on the MAE feature loss, applied per token to the normalized "
                             "squared residual (helpers/mae_feature.py); l2 = the original loss")
    parser.add_argument('--mae_loss_scale', type=float, default=1.0,
                        help="scale c of --mae_loss_type (residuals are ~1 for an unrelated pair)")
    parser.add_argument('--mae_bf16', default=False, type=lambda x: bool(strtobool(x)))  # keep the frozen MAE in bf16 (convs already run in bf16 under autocast); halves its memory, needed for mae_latent_640 on a 24 GB card
    parser.add_argument('--mae_search', default=False, type=lambda x: bool(strtobool(x)),
                        help="Match data points to pool samples by the latent-MAE feature distance (the "
                             "--mae_coef loss per pair, with fixed per-key scales from the data) instead of "
                             "latent L2. Exact over all pool x data pairs, so meant for small datasets.")
    parser.add_argument('--force_factor', type=float, default=5)  # sampling factor for imle, i.e., force_factor * len(dataset)
    parser.add_argument('--change_coef', type=float, default=0.04)  # \gamma in the paper, rate of change of the thresholds, tau_i
    parser.add_argument('--change_threshold', type=float, default=1)  # starting threshold
    parser.add_argument('--n_mpl', type=int, default=8)  # mapping network layers
    parser.add_argument('--latent_lr', type=float, default=0.0001)  # learning rate for optimizing latent codes -- not used
    parser.add_argument('--latent_decay', type=float, default=0.0)  # learning rate decay for optimizing latent codes -- not used
    parser.add_argument('--latent_epoch', type=int, default=0)  # number of epochs for optimizing latent codes -- not used
    parser.add_argument('--reconstruct_iter_num', type=int, default=100000)  # number of iterations for reconstructing images using backtracking
    parser.add_argument('--imle_force_resample', type=int, default=5)  # number of iterations to wait before ignoringthe threshold and resample anyway
    parser.add_argument('--snoise_factor', type=int, default=8)  # spatial noise factor
    parser.add_argument('--max_hierarchy', type=int, default=256)  # maximum hierarchy level for spatial noise, i.e., 64 means up to 64x64 spatial noise but not higher resolution
    parser.add_argument('--load_strict', type=int, default=1)  # whether to load checkpoints strict
    parser.add_argument('--lpips_path', type=str, default='./lpips')  # path to lpips weights
    parser.add_argument('--image_size', type=int, default=256)  # image size of dataset -- possible to downsample the dataset
    parser.add_argument('--num_images_to_generate', type=int, default=100)
    parser.add_argument('--mode', type=str, default='train')  # mode of running, train, eval, reconstruct, generate

    # eval_fid_smart: reject blurry samples based on patch-max grayscale Laplacian variance
    # (matches filter_blurry_samples_patch.py). Higher score = sharper.
    parser.add_argument('--reject_threshold', type=float, default=1500.0)
    parser.add_argument('--reject_patch_size', type=int, default=32)
    parser.add_argument('--reject_max_attempts', type=int, default=20)

    # eval_fid_smart_roundtrip: oversample, then keep the best-K by VAE round-trip
    # reconstruction cost (encode->decode a generated image, measure how much it changed).
    parser.add_argument('--roundtrip_metric', type=str, default='lpips', choices=['lpips', 'mse'],
                        help="which round-trip cost to reject by (both are always computed and logged)")
    parser.add_argument('--roundtrip_keep_frac', type=float, default=0.8333,
                        help="fraction of the oversample to keep (best-K by cost). Generates "
                             "ceil(roundtrip_target / keep_frac) samples, keeps the target lowest-cost.")
    parser.add_argument('--roundtrip_target', type=int, default=50000,
                        help="number of kept samples FID is computed over")
    parser.add_argument('--roundtrip_lpips_path', type=str, default='lpips/weights/v0.1/vgg.pth',
                        help="repo-local LPIPS-VGG lin-layer weights (no download)")

    # generate_smart_roundtrip: reject-and-save. Keep resampling until roundtrip_target
    # accepted samples are written to disk, rejecting any with round-trip cost > threshold.
    parser.add_argument('--roundtrip_reject_threshold', type=float, default=0.1,
                        help="reject a sample if its round-trip cost (roundtrip_metric) exceeds this")
    parser.add_argument('--roundtrip_max_oversample', type=float, default=10.0,
                        help="per-rank safety cap: generate at most ceil(quota * this) samples "
                             "before giving up on reaching the accepted quota")
    parser.add_argument('--roundtrip_save_subdir', type=str, default='fid',
                        help="where to write accepted samples (generate_smart_roundtrip / "
                             "generate_per_class_roundtrip modes): a relative path is placed under "
                             "save_dir; an ABSOLUTE path is used verbatim, so you can write "
                             "anywhere, even outside the repo")

    # generate_per_class_roundtrip: reject-and-save, one folder per class.
    parser.add_argument('--per_class_count', type=int, default=20,
                        help="number of round-trip-accepted samples to save per class")
    parser.add_argument('--per_class_classes', type=int, nargs='+', default=None,
                        help="class ids to generate for (space-separated); if unset, all "
                             "num_classes classes are used")

    # In-memory FID against precomputed reference stats (mu/sigma) in an npz file.
    parser.add_argument('--fid_ref_npz', type=str, default='evaluation/VIRTUAL_imagenet256_labeled.npz',
                        help="reference npz containing 'mu' and 'sigma' for FID")
    parser.add_argument('--fid_inception_weights', type=str, default='',
                        help="optional local path to pt_inception-2015-12-05-6726825d.pth (else auto-download)")
    parser.add_argument('--fid_inception_batch', type=int, default=50,
                        help="batch size for the Inception forward pass during FID feature extraction")
    parser.add_argument('--fid_save_pt', default=False, type=lambda x: bool(strtobool(x)),
                        help="also save per-rank Inception features to {save_dir}/fid_features_rank*.pt")
    
    parser.add_argument('--use_adaptive', default=False, type=lambda x: bool(strtobool(x)))  # whether to use adaptive imle
    parser.add_argument('--zero_init', default=True, type=lambda x: bool(strtobool(x)))  # whether to use adaptive imle

    parser.add_argument('--viz_freq', type=int, default=20)

    parser.add_argument('--angle', type=float, default=0.0)  # angle to splatter
    parser.add_argument('--use_splatter', default=False, type=lambda x: bool(strtobool(x)))  # whether to use splatter
    
    parser.add_argument('--use_gaussian', default=False, type=lambda x: bool(strtobool(x)))  # whether to use splatter
    parser.add_argument('--gaussian_std', type=float, default=0.1)  # gaussian std
    # parser.add_argument('--mode', type=str, default='lpips', choices=['lpips', 'l2', 'combined']) # search type for nearest neighbour search

    parser.add_argument('--use_multi_res', default=True, type=lambda x: bool(strtobool(x)))  # whether to use nearest neighbour search
    parser.add_argument('--align_corners', default=False, type=lambda x: bool(strtobool(x)))  # whether to use nearest neighbour search
    parser.add_argument('--frac_loss', default=False, type=lambda x: bool(strtobool(x)))  # whether to use fractional loss scaling
    parser.add_argument('--use_stopgrad_for_intermediate', default=False, type=lambda x: bool(strtobool(x)))  # whether to use stopgrad for intermediate targets

    parser.add_argument('--multi_res_scales', default='', type=str)  # extra multi-res dimension
    parser.add_argument('--multi_res_reduce', type=str, default='mean', choices=['sum', 'mean'])  # combine per-resolution multi-res losses by sum (each full weight) or mean (divide by #resolutions)

    # parser.add_argument('--use_splatter_snoise', default=False, type=lambda x: bool(strtobool(x)))  # whether to use splatter snoise

    parser.add_argument('--use_snoise', default=False, type=lambda x: bool(strtobool(x)))  # whether to use spatial noise

    parser.add_argument('--search_type', type=str, default='lpips', choices=['lpips', 'l2', 'combined', 'vae']) # search type for nearest neighbour search
    parser.add_argument('--l2_search_downsample', type=float, default=1.0) # downsample factor for l2 search

    parser.add_argument('--autoencoder_type', type=str, default='kl', choices=['tiny', 'kl', 'eqvae', 'eq-vae', 'eq-vae-ema', 'vr-eq', 'eq-sdxl'])
    parser.add_argument('--autoencoder_name_or_path', type=str, default='')
    parser.add_argument('--autoencoder_subfolder', type=str, default='')
    parser.add_argument('--autoencoder_decode_for_metrics', default=True, type=lambda x: bool(strtobool(x)))
    parser.add_argument('--vae_grad_ckpt', default=False, type=lambda x: bool(strtobool(x)))  # gradient checkpointing in the VAE decoder for the differentiable LPIPS/DINO decode; needed for --lpips_coef at n_batch 32 on a 24 GB card

    parser.add_argument('--use_comet', default=False, type=lambda x: bool(strtobool(x)))
    parser.add_argument('--comet_name', type=str, default='AdaptiveIMLE')  # used in comet.ml
    parser.add_argument('--comet_api_key', type=str, default='')  # comet.ml api key -- leave blank to disable comet.ml
    parser.add_argument('--comet_experiment_key', type=str, default='')

    parser.add_argument("--convnext_expansion", type=int, default=4, help="expansion factor for convnext")
    parser.add_argument("--convnext_norm", default='rmsnorm',choices=["layernorm", "rmsnorm"], help="norm type for convnext block")
    parser.add_argument("--convnext_norm_eps", type=float, default=1e-3, help="epsilon for convnext norm")
    parser.add_argument("--use_convnext_bias", default=True, type=lambda x: bool(strtobool(x)))  # whether to use se block
    parser.add_argument("--use_convnext_weight", default=False, type=lambda x: bool(strtobool(x)))  # whether to use se block

    parser.add_argument("--use_se", default=True, type=lambda x: bool(strtobool(x)))  # whether to use se block
    parser.add_argument("--se_reduction", type=int, default=16, help="reduction factor for se block")
    parser.add_argument("--dropout_p", type=float, default=0.0, help="dropout rate for convnext block")

    parser.add_argument('--imle_db_topk', type=int, default=10)  # top-k for imle database search
    parser.add_argument('--faiss_use_cpu', default=False, type=lambda x: bool(strtobool(x)))  # use CPU FAISS IndexFlatL2 instead of GPU index

    # RS-IMLE (Vashist et al. 2024): before the NN search, reject every pool sample within
    # rs_radius (plain L2, in the NN-search feature space) of ANY data point, then match each
    # data point to its nearest surviving sample.
    parser.add_argument('--use_rs_imle', default=False, type=lambda x: bool(strtobool(x)))
    parser.add_argument('--rs_radius', type=float, default=0.0)  # fixed rejection radius epsilon

    # Reverse IMLE (class-conditional only): besides every real image pulling its matched sample (IMLE), some of the
    # UNMATCHED pool samples are pulled toward their own nearest real image, with the same losses. Targets samples
    # far from all data, which plain IMLE never corrects. Watch pool_coverage / pool_top_share for mode collapse.
    parser.add_argument('--reverse_imle', default=False, type=lambda x: bool(strtobool(x)))
    parser.add_argument('--reverse_imle_n', type=int, default=50)         # reverse pairs per class per resample
    parser.add_argument('--reverse_imle_coef', type=float, default=1.0)   # loss weight of a reverse pair (forward pair = 1)
    parser.add_argument('--reverse_imle_worst', type=int, default=150)    # draw them at random from the this-many farthest unmatched samples of the class; 0 = from all unmatched
    parser.add_argument('--reverse_imle_max_per_image', type=int, default=1)  # reverse pairs a single real image may attract per resample (exceeded only if needed to reach reverse_imle_n); 0 = no cap

    # Class-wise MMD regularizer in the latent-MAE feature space (class-conditional, needs --mae_coef > 0; see
    # helpers/mae_mmd.py). Each step, groups of --mmd_gpus_per_class GPUs each take one class: world_size /
    # mmd_gpus_per_class classes per step. Their samples ride along in the normal generator forward.
    parser.add_argument('--mmd_coef', type=float, default=0.0)           # weight of the MMD^2 term; 0 = off
    parser.add_argument('--mmd_gpus_per_class', type=int, default=4)     # GPUs sharing one class per step
    parser.add_argument('--mmd_n_gen', type=int, default=128)            # generated samples per class per step (split over those GPUs)
    parser.add_argument('--mmd_n_real', type=int, default=200)           # real images per class per step (split over those GPUs)
    parser.add_argument('--mmd_bandwidths', type=str, default='1.0')     # comma-separated RBF widths, summed (x the per-set median distance)
    parser.add_argument('--mmd_sets', type=str, default='all', choices=['all', 'stage1', 'stage12'])
    parser.add_argument('--mmd_stage12_weight', type=float, default=1.0)  # loss weight of the stage-1-2 sets (others 1): weighted mean over sets
    # Global MMD (helpers/mae_mmd.MAEGlobalMMD): all classes pooled, on the MAE's image-level features, fresh samples with
    # random labels vs random real images each step. Independent of --mmd_coef; needs --mae_coef > 0.
    parser.add_argument('--mmd_global_coef', type=float, default=0.0)    # weight of the global MMD^2 term; 0 = off
    parser.add_argument('--mmd_global_n_gen', type=int, default=32)      # generated samples per GPU per step
    parser.add_argument('--mmd_global_n_real', type=int, default=32)     # real images per GPU per step  # MAE feature sets MMD uses: all 85, stage 1 (conv1 + layer1, 32x32), or stages 1-2
    # Global MMD features: 'mae' = the MAE's 25 image-level sets; 'latent' = 6 image-level statistics of the SD-VAE
    # latents (channel mean, std, 2x2 / 4x4 patch std, log power in 8 radial frequency bands, norm).
    parser.add_argument('--mmd_global_space', type=str, default='mae', choices=['mae', 'latent'])
    # Drop the std summaries (std, 2x2 / 4x4 patch std) of the stage-1-2 MAE maps from both MMD terms (85 -> 67
    # class-wise sets, 25 -> 19 global sets): the sets that ask each image for more fine texture.
    parser.add_argument('--mmd_drop_fine_std', default=False, type=lambda x: bool(strtobool(x)))
    # 3x3 conv on the DiT's unpatchified output, identity-initialised (same function at step 0), in its own optimizer
    # group (fresh Adam state, no weight decay) at --dit_out_conv_lr.
    parser.add_argument('--dit_out_conv', default=False, type=lambda x: bool(strtobool(x)))
    parser.add_argument('--dit_out_conv_lr', type=float, default=1e-4)

    parser.add_argument('--num_classes', type=int, default=0,
                        help='Number of classes for conditional generation. 0 = unconditional.')
    parser.add_argument('--pool_size_per_class', type=int, default=0,
                        help='Candidate pool size per class. 0 = derive from force_factor * (sz/num_classes).')

    parser.add_argument('--nn_search_batch', type=int, default=4096)  # batch size for FAISS queries
    parser.add_argument('--nn_search_normalize', default=False, type=lambda x: bool(strtobool(x)))  # L2-normalize queries and dataset before NN search
    parser.add_argument('--compress_comm', default=True, type=lambda x: bool(strtobool(x)))  # compress DDP communication with bfloat16/float16
    parser.add_argument('--ddp_comm_hook', type=str, default='none', choices=['none', 'bf16'])  # bf16: DDP gradient all-reduce in bf16 (halves traffic; for comm-bound runs, e.g. DiT-L/2 over PCIe)
    parser.add_argument('--num_workers', type=int, default=4)  # DataLoader worker count
    parser.add_argument('--prefetch_factor', type=int, default=4)  # DataLoader prefetch factor
    parser.add_argument('--latent_spatial_size', type=int, default=0,
                        help='Override latent spatial size. 0 = auto-detect from dec_blocks.')

    parser.add_argument("--loss_type", default='l2',choices=["l2", "huber", "pseudo_l1", "cauchy", "mclure", "rmse", "welsch"], help="type of loss")
    parser.add_argument("--huber_delta", type=float, default=0.05, help="delta for huber loss")
    parser.add_argument("--loss_scale", type=float, default=4.0, help="scale for general robust losses, e.g. pseudo-huber, pseudo-l1, cauchy")
    
    # some metric args
    parser.add_argument("--space", choices=["z", "w"], help="space that PPL calculated with")
    parser.add_argument("--batch", type=int, default=16, help="batch size for the models")
    parser.add_argument("--n_sample", type=int, default=5000, help="number of the samples for calculating PPL",)
    parser.add_argument("--size", type=int, default=256, help="output image sizes of the generator")
    parser.add_argument("--eps", type=float, default=1e-4, help="epsilon for numerical stability")
    parser.add_argument("--ppl_snoise", type=int, default=0, help="whether to interpolate spatial noise in PPL")
    parser.add_argument("--sampling", default="end", choices=["end", "full"], help="set endpoint sampling method",)
    parser.add_argument("--step", type=float, default=0.1, help="step size for interpolation")
    parser.add_argument('--ppl_save_name', type=str, default='ppl')
    parser.add_argument("--fid_factor", type=int, default=5, help="number of the samples for calculating FID")
    parser.add_argument("--fid_freq", type=int, default=500, help="frequency of calculating fid")
    parser.add_argument('--fid_use_ema', default=False, type=lambda x: bool(strtobool(x)),
                        help="score the EMA weights instead of the raw ones in the in-training FID (and so in best_fid)")
    parser.add_argument('--fid_in_memory', default=True, type=lambda x: bool(strtobool(x)),
                        help="in-training FID / precision / recall on in-memory samples "
                             "(helpers/inmemory_metrics.py, same numbers as the folder pipeline); "
                             "False writes the samples as PNGs to {save_dir}/fid/ as before")
    parser.add_argument('--fid_reference', type=str, default='data', choices=['data', 'npz'],
                        help="in-memory FID reference: 'data' = the real images in {data_root}/img "
                             "(FID + precision/recall, cleanfid); 'npz' = precomputed Inception stats "
                             "(mu/sigma) in --fid_ref_npz, pytorch-fid Inception, FID only (for runs "
                             "with no real images, e.g. --hps imagenet_latents)")
    parser.add_argument('--fid_n_samples', type=int, default=5000,
                        help="samples per in-training FID pass (capped at train_len * --fid_factor)")
    parser.add_argument('--cache_dir', type=str, default='./cache', help='Directory for on-disk caches (image tensors and latent projections).')
    parser.add_argument('--use_cache', default=True, type=lambda x: bool(strtobool(x)), help='Enable disk caching of image tensors and latent projections.')
    parser.add_argument('--cache_dataset_id', type=str, default='', help='Stable dataset identifier for cache keys. When set, replaces the absolute data_root path in the cache hash so caches are portable across machines with different dataset paths.')
    return parser

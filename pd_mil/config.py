"""Command-line configuration for PD-MIL training/evaluation."""

import argparse


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PD-MIL: Part-Discovery MIL for WSI classification")

    # --- Data ---
    p.add_argument("--train_manifest", type=str, required=True, help="Path to train manifest JSON")
    p.add_argument("--test_manifest", type=str, default=None, help="Path to test/val manifest JSON")
    p.add_argument("--feat_dir", type=str, required=True, help="Directory containing patch feature files")
    p.add_argument("--preload_mode", type=str, default="lazy", choices=["lazy", "preload", "mmap"])
    p.add_argument("--mmap_cache_dir", type=str, default=None, help="Cache dir for preload_mode='mmap'")
    p.add_argument("--feat_key", type=str, default="features", help="Dataset key for features in .h5/.pt dict")
    p.add_argument("--coords_key", type=str, default="coords", help="Dataset key for patch coordinates")
    p.add_argument("--no_coords", action="store_true", help="Disable loading patch coordinates (skips spatial losses)")

    # --- Task ---
    p.add_argument("--task_type", type=str, default="multiclass", choices=["multiclass", "binary", "multilabel"])
    p.add_argument("--num_classes", type=int, required=True)

    # --- Model ---
    p.add_argument("--input_dim", type=int, required=True, help="Dimension of input patch features")
    p.add_argument("--feature_dim", type=int, default=0, help="Projected feature dim (0 = same as input_dim)")
    p.add_argument("--num_prototypes", type=int, default=8, help="Number of foreground prototypes (K)")
    p.add_argument("--part_dropout", type=float, default=0.3)
    p.add_argument("--modulation_type", type=str, default="layer_norm",
                   choices=["layer_norm", "original", "parallel_mlp", "none"])
    p.add_argument("--modulation_orth", action=argparse.BooleanOptionalAction, default=True,
                   help="Apply orthogonality loss on modulated features")
    p.add_argument("--classifier_type", type=str, default="linear", choices=["linear", "independent_mlp"])
    p.add_argument("--gumbel_softmax", action="store_true")
    p.add_argument("--gumbel_softmax_temperature", type=float, default=1.0)
    p.add_argument("--gumbel_softmax_hard", action="store_true")
    p.add_argument("--noise_variance", type=float, default=0.0)
    p.add_argument("--no_pre_norm", action="store_true", help="Disable input LayerNorm")

    # --- Loss weights ---
    p.add_argument("--l_class", type=float, default=1.0)
    p.add_argument("--l_presence", type=float, default=1.0)
    p.add_argument("--l_orth", type=float, default=1.0)
    p.add_argument("--l_entropy", type=float, default=0.0)
    p.add_argument("--l_tv", type=float, default=1.0, help="Graph total-variation weight (patch proximity)")
    p.add_argument("--l_conc", type=float, default=0.0, help="Spatial concentration weight (patch coordinates)")
    p.add_argument("--knn_k", type=int, default=8, help="k for the patch k-NN proximity graph")
    p.add_argument("--tv_max_patches", type=int, default=2048)
    p.add_argument("--conc_max_patches", type=int, default=4096)
    p.add_argument("--label_smoothing", type=float, default=0.0)

    # --- Training ---
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_norm_clip", type=float, default=1.0)
    p.add_argument("--grad_accumulation_steps", type=int, default=1)
    p.add_argument("--balanced_sampling", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--snapshot_dir", type=str, default="./checkpoints")
    p.add_argument("--log_freq", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--resume", type=str, default=None, help="Path to a snapshot to resume / evaluate")

    return p


def parse_args(argv=None) -> argparse.Namespace:
    args = get_parser().parse_args(argv)
    if args.feature_dim == 0:
        args.feature_dim = None
    args.multi_label = args.task_type == "multilabel"
    if args.task_type == "binary" and args.num_classes != 2:
        raise ValueError("--task_type binary requires --num_classes 2")
    return args

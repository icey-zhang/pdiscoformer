"""PD-MIL training / evaluation entrypoint.

Example (multi-class subtyping)::

    python train_pdmil.py --train_manifest train.json --test_manifest val.json \
        --feat_dir /data/feats --task_type multiclass --num_classes 5 \
        --input_dim 1024 --num_prototypes 8

Example (binary tumour present/absent)::

    python train_pdmil.py ... --task_type binary --num_classes 2

Example (multi-label)::

    python train_pdmil.py ... --task_type multilabel --num_classes 12
"""

import random

import numpy as np
import torch

from pd_mil.config import parse_args
from pd_mil.data import WSIBagDataset
from pd_mil.engine import PDMILTrainer
from pd_mil.losses import PDMILLoss, build_task_loss
from pd_mil.models import build_pd_mil


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_multilabel_pos_weight(labels) -> torch.Tensor:
    mat = torch.tensor([list(map(float, lb)) for lb in labels], dtype=torch.float32)
    pos = mat.sum(dim=0)
    neg = mat.shape[0] - pos
    return (neg / pos.clamp_min(1.0)).clamp(max=100.0)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_dataset = WSIBagDataset(
        manifest_path=args.train_manifest, feat_dir=args.feat_dir, multi_label=args.multi_label,
        preload_mode=args.preload_mode, mmap_cache_dir=args.mmap_cache_dir,
        feat_key=args.feat_key, coords_key=args.coords_key, load_coords=not args.no_coords)
    test_dataset = None
    if args.test_manifest:
        test_dataset = WSIBagDataset(
            manifest_path=args.test_manifest, feat_dir=args.feat_dir, multi_label=args.multi_label,
            preload_mode="lazy", feat_key=args.feat_key, coords_key=args.coords_key,
            load_coords=not args.no_coords)

    model = build_pd_mil(args)

    pos_weight = None
    if args.task_type == "multilabel":
        pos_weight = compute_multilabel_pos_weight(train_dataset.labels)
    task_criterion = build_task_loss(
        args.task_type, args.num_classes, label_smoothing=args.label_smoothing, pos_weight=pos_weight)

    loss_module = PDMILLoss(
        task_criterion=task_criterion, num_foreground=args.num_prototypes,
        l_class=args.l_class, l_presence=args.l_presence, l_orth=args.l_orth,
        l_entropy=args.l_entropy, l_tv=args.l_tv, l_conc=args.l_conc,
        knn_k=args.knn_k, tv_max_patches=args.tv_max_patches, conc_max_patches=args.conc_max_patches)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"[PD-MIL] resumed weights from {args.resume}")

    trainer = PDMILTrainer(
        model=model, train_dataset=train_dataset, test_dataset=test_dataset,
        loss_module=loss_module, optimizer=optimizer, scheduler=scheduler,
        task_type=args.task_type, num_classes=args.num_classes, multi_label=args.multi_label,
        batch_size=args.batch_size, num_workers=args.num_workers, max_epochs=args.epochs,
        device=args.device, use_amp=args.use_amp, grad_norm_clip=args.grad_norm_clip,
        grad_accumulation_steps=args.grad_accumulation_steps, balanced_sampling=args.balanced_sampling,
        snapshot_dir=args.snapshot_dir, log_freq=args.log_freq)

    if args.eval_only:
        trainer.evaluate()
    else:
        trainer.train()


if __name__ == "__main__":
    main()

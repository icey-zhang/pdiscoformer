"""Single-process training/evaluation loop for PD-MIL."""

import os
from typing import Optional

import torch
from torch.utils.data import DataLoader

from pd_mil.data import BagCollator, LabelBalancedSampler
from pd_mil.losses import PDMILLoss
from pd_mil.metrics import MetricTracker


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self):
        return self.sum / self.count if self.count else 0.0


class PDMILTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_dataset,
        test_dataset,
        loss_module: PDMILLoss,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
        task_type: str,
        num_classes: int,
        multi_label: bool,
        batch_size: int = 1,
        num_workers: int = 4,
        max_epochs: int = 50,
        device: str = "cuda",
        use_amp: bool = True,
        grad_norm_clip: float = 1.0,
        grad_accumulation_steps: int = 1,
        balanced_sampling: bool = False,
        snapshot_dir: str = "./checkpoints",
        log_freq: int = 10,
    ) -> None:
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.model = model.to(self.device)
        self.loss_module = loss_module.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.task_type = task_type
        self.num_classes = num_classes
        self.max_epochs = max_epochs
        self.grad_norm_clip = grad_norm_clip
        self.accum_steps = max(1, grad_accumulation_steps)
        self.log_freq = log_freq
        self.snapshot_dir = snapshot_dir
        os.makedirs(snapshot_dir, exist_ok=True)

        collate = BagCollator(multi_label=multi_label)
        sampler = None
        shuffle = True
        if balanced_sampling:
            sampler = LabelBalancedSampler(train_dataset.labels, multi_label=multi_label)
            shuffle = False
        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
            num_workers=num_workers, collate_fn=collate, pin_memory=(self.device == "cuda"), drop_last=False)
        self.test_loader = None
        if test_dataset is not None:
            self.test_loader = DataLoader(
                test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                collate_fn=collate, pin_memory=(self.device == "cuda"), drop_last=False)

        self.use_amp = use_amp and self.device == "cuda"
        self.amp_dtype = torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.amp_dtype == torch.float16))

        self.train_metrics = MetricTracker(task_type, num_classes)
        self.test_metrics = MetricTracker(task_type, num_classes)
        self.best_metric = -float("inf")

    def _move(self, batch):
        feats = batch["feats"].to(self.device, non_blocking=True)
        mask = batch["mask"].to(self.device, non_blocking=True)
        labels = batch["labels"].to(self.device, non_blocking=True)
        coords = batch["coords"]
        if coords is not None:
            coords = coords.to(self.device, non_blocking=True)
        return feats, mask, labels, coords

    def _run_epoch(self, epoch: int, train: bool):
        loader = self.train_loader if train else self.test_loader
        self.model.train(train)
        meter = AverageMeter()
        tracker = self.train_metrics if train else self.test_metrics
        tracker.reset()
        last_idx = len(loader) - 1

        for it, batch in enumerate(loader):
            feats, mask, labels, coords = self._move(batch)
            with torch.set_grad_enabled(train), torch.amp.autocast(
                device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp
            ):
                all_features, maps, scores = self.model(feats, mask)
                loss, logits, comps = self.loss_module(
                    scores, maps, all_features, mask, labels, coords=coords, compute_reg=train)

            if train:
                self.scaler.scale(loss / self.accum_steps).backward()
                if (it + 1) % self.accum_steps == 0 or it == last_idx:
                    if self.grad_norm_clip:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

            meter.update(comps["loss_total"], feats.size(0))
            tracker.update(logits, labels)
            if it % self.log_freq == 0:
                phase = "train" if train else "eval"
                print(f"[{phase}] epoch {epoch} iter {it}/{last_idx} loss {comps['loss_total']:.4f}")

        metrics = tracker.compute()
        return meter.avg, metrics

    def train(self):
        for epoch in range(1, self.max_epochs + 1):
            train_loss, train_metrics = self._run_epoch(epoch, train=True)
            if self.scheduler is not None:
                self.scheduler.step()
            print(f"[epoch {epoch}] train_loss={train_loss:.4f} metrics={_fmt(train_metrics)}")

            if self.test_loader is not None:
                with torch.inference_mode():
                    val_loss, val_metrics = self._run_epoch(epoch, train=False)
                primary = self.test_metrics.primary_metric(val_metrics)
                print(f"[epoch {epoch}] val_loss={val_loss:.4f} metrics={_fmt(val_metrics)} primary={primary:.4f}")
                if primary > self.best_metric:
                    self.best_metric = primary
                    self._save("best", epoch, val_metrics)
            self._save("last", epoch, train_metrics)
        print(f"[done] best primary metric = {self.best_metric:.4f}")

    @torch.inference_mode()
    def evaluate(self):
        if self.test_loader is None:
            raise RuntimeError("No test dataset provided for evaluation.")
        val_loss, val_metrics = self._run_epoch(0, train=False)
        print(f"[eval] loss={val_loss:.4f} metrics={_fmt(val_metrics)}")
        return val_metrics

    def _save(self, tag: str, epoch: int, metrics: dict):
        path = os.path.join(self.snapshot_dir, f"snapshot_{tag}.pt")
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "epoch": epoch,
                "metrics": metrics,
                "task_type": self.task_type,
                "num_classes": self.num_classes,
            },
            path,
        )


def _fmt(metrics: dict) -> str:
    return " ".join(f"{k}={v:.4f}" for k, v in metrics.items())

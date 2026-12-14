"""nnU-Net trainer for Kaggle sessions (12 h hard limit). Copied into the installed nnunetv2 package by
kernel_train.py; every setting comes from environment variables so a new run only needs a new config:

  NNK_EPOCHS      max epochs (default 1000, the nnU-Net default)
  NNK_HOURS       training time budget; after 3 epochs the epoch time is measured and num_epochs is cut so
                  the poly LR schedule still reaches 0 inside the budget (then validation runs as usual)
  NNK_LR          initial learning rate (default 1e-2)
  NNK_ITERS       iterations per epoch (default 250)
  NNK_SAVE_EVERY  checkpoint_latest period in epochs (default 5)
  NNK_TTA         1 = mirroring test-time augmentation at validation/inference, 0 = off (about 4x faster)
  NNK_RESTART     1 = warm restart when resuming: the poly LR starts again at NNK_LR from the resumed epoch and
                  reaches 0 at the (budget-cut) last epoch, instead of continuing the old schedule
  NNK_WARMUP      linear LR warm-up over this many epochs after the (re)start (default 0)
  NNK_OVERSAMPLE  fraction of patches forced to contain foreground (nnU-Net default 0.33)
  NNK_VAL_ITERS   pseudo-Dice validation iterations per epoch (nnU-Net default 50)
  NNK_SEED        random seed (default 2026) for Python, NumPy and PyTorch, set before the network is built.
                  It fixes the weight initialisation and the main-process draws; nnU-Net's multi-process data
                  augmentation and cuDNN are not made deterministic, so two runs are not bit-for-bit identical.
                  The published runs (final-*, opt-*) were trained before this option, without a fixed seed.
"""
import os
import random
from time import time

import numpy as np
import torch

DEFAULT_SEED = 2026


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class RestartPolyLR:
    """Poly LR (exponent 0.9) counted from epoch e0, with an optional linear warm-up. Same interface as
    nnU-Net's PolyLRScheduler as far as the trainer uses it: step(epoch) and a writable max_steps."""

    def __init__(self, optimizer, initial_lr, e0, max_steps, warmup=0, exponent=0.9):
        self.optimizer, self.initial_lr, self.e0 = optimizer, initial_lr, e0
        self.max_steps, self.warmup, self.exponent = max_steps, warmup, exponent

    def lr(self, epoch):
        e, n = epoch - self.e0, max(1, self.max_steps - self.e0)
        lr = self.initial_lr * max(0.0, 1 - e / n) ** self.exponent
        if e < self.warmup:
            lr *= (e + 1) / (self.warmup + 1)
        return lr

    def step(self, current_step=None):
        lr = self.lr(current_step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self._last_lr = [lr]

    def get_last_lr(self):
        return self._last_lr


class nnUNetTrainer_Kaggle(nnUNetTrainer):
    # explicit signature: nnUNetTrainer.__init__ reads the subclass's parameter names (no *args/**kwargs)
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        self.seed = int(os.environ.get("NNK_SEED", DEFAULT_SEED))
        seed_everything(self.seed)
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("NNK_EPOCHS", 1000))
        self.initial_lr = float(os.environ.get("NNK_LR", 1e-2))
        self.num_iterations_per_epoch = int(os.environ.get("NNK_ITERS", 250))
        self.save_every = int(os.environ.get("NNK_SAVE_EVERY", 5))
        self.budget_s = float(os.environ.get("NNK_HOURS", 1e6)) * 3600
        self.tta = os.environ.get("NNK_TTA", "1") == "1"
        self.restart = os.environ.get("NNK_RESTART", "0") == "1"
        self.warmup = int(os.environ.get("NNK_WARMUP", 0))
        self.oversample_foreground_percent = float(os.environ.get("NNK_OVERSAMPLE", self.oversample_foreground_percent))
        self.num_val_iterations_per_epoch = int(os.environ.get("NNK_VAL_ITERS", self.num_val_iterations_per_epoch))
        self._t0 = None

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        out = super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        if not self.tta:
            self.inference_allowed_mirroring_axes = None  # mirroring stays on as training augmentation
        return out

    def on_train_start(self):
        super().on_train_start()  # initialises (fresh run) or was initialised by load_checkpoint (resume)
        self._t0, self._e0 = time(), self.current_epoch
        if self.restart or self.warmup:
            e0 = self.current_epoch if self.restart else 0
            self.lr_scheduler = RestartPolyLR(self.optimizer, self.initial_lr, e0, self.num_epochs, self.warmup)
        self.print_to_log_file(f"NNK: start epoch {self._e0}, lr {self.initial_lr}, restart {self.restart}, warmup "
                               f"{self.warmup}, oversample {self.oversample_foreground_percent}, val iters "
                               f"{self.num_val_iterations_per_epoch}, tta {self.tta}, budget {self.budget_s / 3600:.2f} h, "
                               f"seed {self.seed}")

    def on_epoch_end(self):
        super().on_epoch_end()  # increments current_epoch
        done = self.current_epoch - self._e0
        if done == 3 or (done > 3 and done % 10 == 0):
            per_epoch = (time() - self._t0) / done
            fit = self.current_epoch + int((self.budget_s - (time() - self._t0)) / per_epoch)
            new = max(self.current_epoch + 1, min(self.num_epochs, fit))
            if new != self.num_epochs:
                self.print_to_log_file(f"time budget: {per_epoch:.0f} s/epoch -> num_epochs {self.num_epochs} -> {new}")
                self.num_epochs = new
                self.lr_scheduler.max_steps = new

    def run_training(self):
        # same loop as nnUNetTrainer.run_training, but num_epochs may shrink while training
        import torch
        self.on_train_start()
        while self.current_epoch < self.num_epochs:
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = [self.train_step(next(self.dataloader_train)) for _ in range(self.num_iterations_per_epoch)]
            self.on_train_epoch_end(train_outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = [self.validation_step(next(self.dataloader_val))
                               for _ in range(self.num_val_iterations_per_epoch)]
                self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()
        self.on_train_end()

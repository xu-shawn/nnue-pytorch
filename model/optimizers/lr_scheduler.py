import math
from dataclasses import dataclass

import torch


@dataclass(kw_only=True, frozen=False)
class LRSchedulerConfig:
    wsd_steps: int = 0
    """Number of optimizer steps of the warmup-stable-decay learning rate schedule. 0 keeps the learning rate constant."""

    wsd_warmup_pct: float = 0.05
    """Fraction of the steps spent warming up, linearly from lr / wsd_start_div to lr."""

    wsd_decay_pct: float = 0.25
    """Fraction of the steps, at the end, spent on the cosine decay to lr / (wsd_start_div * wsd_final_div)."""

    wsd_start_div: float = 25
    """Initial lr div factor."""

    wsd_final_div: float = 1e3
    """Final lr div factor, relative to the initial lr."""


class WSDScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Per-step schedule: linear warmup, stable plateau, cosine decay."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_pct: float,
        decay_pct: float,
        start_div: float,
        final_div: float,
        last_epoch: int = -1,
    ):
        self.total_steps = total_steps
        self.warmup_steps = max(1, int(total_steps * warmup_pct))
        decay_steps = max(1, int(total_steps * decay_pct))
        self.decay_start = max(self.warmup_steps, total_steps - decay_steps)
        self.start_factor = 1.0 / start_div
        self.min_factor = 1.0 / (start_div * final_div)
        super().__init__(optimizer, last_epoch=last_epoch)

    def _factor(self, step: int) -> float:
        if step < self.warmup_steps:
            t = step / self.warmup_steps
            return self.start_factor + (1.0 - self.start_factor) * t
        if step < self.decay_start:
            return 1.0
        if step >= self.total_steps - 1:
            return self.min_factor
        t = (step - self.decay_start) / max(1, self.total_steps - 1 - self.decay_start)
        return self.min_factor + 0.5 * (1.0 - self.min_factor) * (
            1.0 + math.cos(math.pi * t)
        )

    def get_lr(self) -> list[float]:
        factor = self._factor(self.last_epoch)
        return [base_lr * factor for base_lr in self.base_lrs]

    def step(self, epoch=None):
        if self.last_epoch < self.total_steps - 1:
            super().step(epoch)


def setup_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    config: LRSchedulerConfig,
) -> list[WSDScheduler]:
    if config.wsd_steps <= 0:
        return []
    return [
        WSDScheduler(
            optimizer,
            total_steps=config.wsd_steps,
            warmup_pct=config.wsd_warmup_pct,
            decay_pct=config.wsd_decay_pct,
            start_div=config.wsd_start_div,
            final_div=config.wsd_final_div,
        )
    ]

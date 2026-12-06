"""Training engine for NNUE.

`SimpleTrainer` provides the training loop used by the project,
while keeping `model.NNUE` as a plain `torch.nn.Module`.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def init_distributed(
    backend: str | None = None,
    local_rank: int | None = None,
    device_type: str | None = None,
):
    """Initialize the distributed process group if multi-process training.

    Returns ``(rank, world_size, local_rank)``.  For single-process runs the
    returned values are ``(0, 1, 0)``.
    """
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))

        if world_size > 1 and dist.is_available():
            if backend is None:
                if device_type == "cpu":
                    backend = "gloo"
                else:
                    backend = "nccl" if torch.cuda.is_available() else "gloo"
            kwargs = {}
            if backend == "nccl":
                # Bind the process group to this rank's GPU. This eagerly
                # forms the NCCL communicator and lets device-less
                # collectives (such as the epoch-end torchmetrics barrier)
                # target the bound device instead of the current-context
                # device, which torch warns about.
                kwargs["device_id"] = torch.device("cuda", local_rank)
            dist.init_process_group(backend, init_method="env://", **kwargs)

    if torch.cuda.is_available() and device_type != "cpu":
        torch.cuda.set_device(local_rank)

    return rank, world_size, local_rank


def is_one_cycle(scheduler: Any) -> bool:
    """Return True if *scheduler* should be stepped per optimizer step."""
    if isinstance(scheduler, dict):
        scheduler = scheduler.get("scheduler", scheduler)
    if scheduler is None:
        return False
    if isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
        return True
    # The project wraps OneCycleLR in SafeOneCycleLR.
    name = scheduler.__class__.__name__
    return "OneCycleLR" in name


def _unwrap_module(module: nn.Module) -> nn.Module:
    """Strip DDP and torch.compile() wrappers until the original module."""
    while isinstance(module, DDP):
        module = module.module
    while hasattr(module, "_orig_mod"):
        module = module._orig_mod
    return module


class SimpleTrainer:
    """Training loop for NNUE.

    The trainer owns the loop, callbacks, logging, checkpointing and basic
    distributed-data-parallel handling.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        schedulers: Iterable[Any] | None,
        max_epochs: int,
        check_val_every_n_epoch: int,
        gradient_clip_val: float,
        log_every_n_steps: int,
        default_root_dir: str | None,
        callbacks: Iterable[Any] | None,
        logger: Any | None,
        device: str | torch.device,
        rank: int,
        world_size: int,
        local_rank: int,
        checkpoint_writer: Any | None = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.max_epochs = max_epochs
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.gradient_clip_val = gradient_clip_val
        self.log_every_n_steps = log_every_n_steps
        self.default_root_dir = default_root_dir or "."
        self.callbacks: list[Any] = list(callbacks) if callbacks is not None else []

        # Accept a single logger or a list.  Expose the first logger as
        # ``self.logger`` (matching the trainer interface) and keep the full list
        # as ``self.loggers`` so metrics can be forwarded to every logger.
        if isinstance(logger, (list, tuple)):
            self.loggers: list[Any] = list(logger)
            self.logger = self.loggers[0] if self.loggers else None
        else:
            self.loggers = [logger] if logger is not None else []
            self.logger = logger

        self.device = torch.device(device)
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.checkpoint_writer = checkpoint_writer

        # Parity aliases used by callbacks and future train.py code.
        self.is_global_zero = self.rank == 0
        self.sanity_checking: bool = False
        self.should_stop: bool = False

        self.current_epoch: int = 0
        self.global_step: int = 0
        self.num_training_batches: int | None = None
        self.num_val_batches: int | None = None
        self.callback_metrics: dict = {}

        # Normalise scheduler list: the project returns either a scheduler or a
        # dict of the form {"scheduler": scheduler, "interval": "step"}.
        self._schedulers: list[Any] = []
        for sch in schedulers or []:
            if isinstance(sch, dict):
                self._schedulers.append(sch.get("scheduler", sch))
            else:
                self._schedulers.append(sch)

        # Move model to the target device and, in multi-process settings, wrap
        # the inner NNUEModel with DDP.  Gradients all-reduce through the model
        # forward pass; the loss is computed outside so callbacks can keep the
        # plain NNUE object as ``self.model``.
        self.model.to(self.device)
        self._params_list = [p for p in self.model.parameters() if p.requires_grad]
        self._fused_adamw_runner = None
        try:
            from model.optimizers.fused_adamw_cuda import FusedAdamWRunner

            if FusedAdamWRunner.is_supported(self.optimizer, self.device):
                unwrapped_inner = _unwrap_module(_unwrap_module(self.model).model)
                ft_mod = getattr(unwrapped_inner, "input", None)
                self._fused_adamw_runner = FusedAdamWRunner(
                    self.optimizer, self.device, ft_module=ft_mod
                )
        except Exception:  # noqa: BLE001
            self._fused_adamw_runner = None
        self._ddp_model: nn.Module | None = None
        self._manual_ddp_ft_params: list[nn.Parameter] = []
        if self.world_size > 1:
            inner_model = _unwrap_module(self.model).model
            inner_model.to(self.device)
            # On CUDA NCCL, exclude large FT weight parameters from DDP's reducer
            # buckets so quantized_double_ft_bwd can overlap 3-stage scatter with
            # zero-copy async NCCL AllReduce directly on grad_weight.
            if (
                self.device.type == "cuda"
                and dist.is_initialized()
                and dist.get_backend() == "nccl"
            ):
                unwrapped_inner = _unwrap_module(inner_model)
                ft_mod = getattr(unwrapped_inner, "input", None)
                if ft_mod is not None and hasattr(ft_mod, "features"):
                    ft_param_ids = {
                        id(p)
                        for f in ft_mod.features
                        for p in f.parameters()
                        if p.requires_grad
                    }
                    ignored_names = [
                        name
                        for name, p in inner_model.named_parameters()
                        if id(p) in ft_param_ids
                    ]
                    if ignored_names:
                        # Set directly on inner_model (top-level module passed to DDP,
                        # including torch.compile OptimizedModule) so DDP.__init__ sees it.
                        object.__setattr__(
                            inner_model,
                            "_ddp_params_and_buffers_to_ignore",
                            ignored_names,
                        )
                        self._manual_ddp_ft_params = [
                            p
                            for _, p in inner_model.named_parameters()
                            if id(p) in ft_param_ids
                        ]
            kwargs = {
                "gradient_as_bucket_view": True,
                "static_graph": True,
                "find_unused_parameters": False,
                "forward_sync_buffers": False,
                "bucket_cap_mb": 50,
            }
            if self.device.type == "cuda":
                kwargs["device_ids"] = [self.local_rank]
                kwargs["output_device"] = self.local_rank
            self._ddp_model = DDP(inner_model, **kwargs)
            if self._manual_ddp_ft_params:
                ignored_set = set(getattr(self._ddp_model, "parameters_to_ignore", ()))
                from model.modules.feature_transformer import (
                    quantized_ft as _qft,
                )

                if ignored_set and all(n in ignored_set for n in ignored_names):
                    _qft.set_ddp_overlap_enabled(True)
                    for p in self._manual_ddp_ft_params:
                        dist.broadcast(p.data, src=0)
                else:
                    # Safety fallback: never double-AllReduce if DDP did not ignore them.
                    self._manual_ddp_ft_params = []
                    _qft.set_ddp_overlap_enabled(False)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _call_callbacks(self, hook: str, *args, **kwargs):
        for cb in self.callbacks:
            method = getattr(cb, hook, None)
            if method is not None:
                method(*args, **kwargs)

    def _move_batch_to_device(self, batch):
        if all(
            not isinstance(t, torch.Tensor) or t.device == self.device for t in batch
        ):
            return batch
        return tuple(
            t.to(self.device, non_blocking=True)
            if isinstance(t, torch.Tensor) and t.device != self.device
            else t
            for t in batch
        )

    def _log_metrics(self, metrics: dict, step: int | None = None):
        if self.rank != 0:
            return
        if not self.loggers:
            return
        for logger in self.loggers:
            logger.log_metrics(metrics, step=step)

    def _training_step(self, batch):
        if self._ddp_model is not None:
            # DDP wraps the inner NNUEModel; run its forward to get scorenet,
            # then compute the loss on the plain NNUE object.
            (
                us,
                them,
                white_indices,
                black_indices,
                _outcome,
                _score,
                layer_stack_indices,
            ) = batch
            quantize = self.global_step >= self.model.config.fake_quant_warmup_steps
            scorenet = self._ddp_model(
                us,
                them,
                white_indices,
                black_indices,
                layer_stack_indices,
                self.model.config.use_fake_act_quantization and quantize,
                self.model.config.use_fake_weight_quantization and quantize,
            )
            loss = _unwrap_module(self.model).compute_loss_with_scorenet(
                scorenet, batch, self.global_step
            )
            outputs = {"loss": loss, "train_loss": loss.detach()}
        else:
            loss = self.model.compute_loss(batch, self.global_step)
            outputs = {"loss": loss, "train_loss": loss.detach()}
        return outputs

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str):
        """Save a checkpoint.

        The checkpoint contains the epoch, global step, model state (which
        already includes optimizer/lambda state from ``NNUE.state_dict``), and
        scheduler states.  The file is written only on rank 0, but the save
        hooks are run on every rank so that in-flight state (e.g. weight
        clipping, optimizer eval mode) stays consistent across processes.
        """
        unwrapped = _unwrap_module(self.model)
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "state_dict": unwrapped.state_dict(),
            "lr_schedulers": [sch.state_dict() for sch in self._schedulers],
        }

        # Model-level hook (e.g. lambda/optimizer state and eval-mode swaps).
        if hasattr(unwrapped, "on_save_checkpoint"):
            unwrapped.on_save_checkpoint(checkpoint)

        # Callback-level hooks.
        self._call_callbacks("on_save_checkpoint", self, checkpoint)

        if self.rank == 0:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if self.checkpoint_writer is not None:
                # Snapshot into the writer's persistent host buffers and
                # serialize on the background thread (training keeps
                # mutating GPU state).
                self.checkpoint_writer.submit(checkpoint, path)
            else:
                torch.save(checkpoint, path)

    def flush_checkpoints(self) -> None:
        """Block until every asynchronous checkpoint write is on disk."""
        if self.checkpoint_writer is not None:
            self.checkpoint_writer.flush()

    def load_checkpoint(self, path: str):
        """Load a checkpoint and return the raw dictionary."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        unwrapped = _unwrap_module(self.model)
        unwrapped.load_state_dict(checkpoint["state_dict"])
        self.current_epoch = checkpoint.get("epoch", 0)
        self.global_step = checkpoint.get("global_step", 0)

        # Restore scheduler states if they were saved.
        scheduler_states = checkpoint.get("lr_schedulers", [])
        for sch, state in zip(self._schedulers, scheduler_states):
            sch.load_state_dict(state)

        # Model-level resume hook (e.g. lambda jitter buffer).
        if hasattr(unwrapped, "on_load_checkpoint"):
            unwrapped.on_load_checkpoint(checkpoint, resuming=True)

        self._call_callbacks("on_load_checkpoint", self, checkpoint)
        if self._fused_adamw_runner is not None:
            self._fused_adamw_runner.invalidate()
        return checkpoint

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def fit(self, train_loader, val_loader=None):
        self.num_training_batches = (
            len(train_loader) if hasattr(train_loader, "__len__") else None
        )

        self._call_callbacks("on_fit_start", self)
        self._call_callbacks("on_train_start", self)

        try:
            for epoch in range(self.current_epoch, self.max_epochs):
                self.current_epoch = epoch
                self._train_epoch(train_loader)

                if (
                    val_loader is not None
                    and (self.current_epoch + 1) % self.check_val_every_n_epoch == 0
                ):
                    self.validate(val_loader)

                if self.should_stop:
                    break

            self._call_callbacks("on_train_end", self)
            self._call_callbacks("on_fit_end", self)
        finally:
            if self._fused_adamw_runner is not None:
                self._fused_adamw_runner.close()
            if self._manual_ddp_ft_params:
                from model.modules.feature_transformer import quantized_ft as _qft

                _qft.set_ddp_overlap_enabled(False)

    def _train_epoch(self, train_loader):
        self.model.train()

        if hasattr(self.model, "on_train_epoch_start"):
            self.model.on_train_epoch_start()
        self._call_callbacks("on_train_epoch_start", self)

        total_train_loss = None
        num_train_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            batch = self._move_batch_to_device(batch)

            if hasattr(self.model, "on_train_batch_start"):
                self.model.on_train_batch_start(batch, batch_idx)
            self._call_callbacks("on_train_batch_start", self, batch, batch_idx)

            outputs = self._training_step(batch)
            loss = outputs["loss"]
            loss_detached = outputs["train_loss"]
            total_train_loss = (
                loss_detached
                if total_train_loss is None
                else (total_train_loss + loss_detached)
            )
            num_train_batches += 1

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            if self._manual_ddp_ft_params:
                from model.modules.feature_transformer import quantized_ft as _qft

                if not _qft.consume_ft_allreduced_flag():
                    # Warmup step (unquantized FT path): AllReduce excluded FT grads directly.
                    works = [
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True)
                        for p in self._manual_ddp_ft_params
                        if p.grad is not None
                    ]
                    for w in works:
                        w.wait()

            if self._fused_adamw_runner is not None:
                grad_scale = None
                if self.gradient_clip_val is not None and self.gradient_clip_val > 0:
                    grads = [p.grad for p in self._params_list if p.grad is not None]
                    if grads:
                        norms = torch._foreach_norm(grads, 2.0)
                        total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.0)
                        grad_scale = (
                            (total_norm + 1e-6) / self.gradient_clip_val
                        ).clamp_(min=1.0)
                cfg = getattr(_unwrap_module(self.model), "config", None)
                write_ft_i16 = bool(
                    cfg is not None
                    and cfg.use_fake_weight_quantization
                    and (self.global_step + 1) >= cfg.fake_quant_warmup_steps
                )
                self._fused_adamw_runner.step(
                    grad_scale=grad_scale, write_ft_i16=write_ft_i16
                )
            else:
                if self.gradient_clip_val is not None and self.gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_val
                    )
                self.optimizer.step()

            # Step OneCycleLR-style schedulers every optimizer step.
            for sch in self._schedulers:
                if is_one_cycle(sch):
                    sch.step()

            self.global_step += 1

            # Store the raw loss tensor (GPU).  Only convert to float
            # when logging is due or when a callback needs the scalar.
            self.callback_metrics["train_loss"] = loss_detached

            if (batch_idx + 1) % self.log_every_n_steps == 0 or (
                batch_idx + 1
            ) == self.num_training_batches:
                # Transfer both scalars together to avoid a separate GPU sync
                # for lambda when logging the loss.
                train_loss, current_lambda = torch.stack(
                    (
                        self.callback_metrics["train_loss"],
                        self.model.current_lambda.mean(),
                    )
                ).tolist()
                self.callback_metrics["train_loss"] = train_loss
                self.callback_metrics["lr"] = sum(
                    group["lr"] for group in self.optimizer.param_groups
                ) / len(self.optimizer.param_groups)
                self.callback_metrics["lambda"] = current_lambda
                self._log_metrics(
                    {
                        key: self.callback_metrics[key]
                        for key in ("train_loss", "lr", "lambda")
                    },
                    step=self.global_step,
                )

            self._call_callbacks("on_train_batch_end", self, batch, batch_idx, outputs)

        # Compute and log epoch-level training loss (synchronized across DDP ranks).
        if total_train_loss is None or num_train_batches == 0:
            train_loss_epoch = float("nan")
        else:
            mean_tensor = total_train_loss / num_train_batches
            if self.world_size > 1:
                dist.all_reduce(mean_tensor, op=dist.ReduceOp.SUM)
                mean_tensor = mean_tensor / self.world_size
            train_loss_epoch = mean_tensor.item()
        self.callback_metrics["train_loss_epoch"] = train_loss_epoch
        self._log_metrics(
            {"train_loss_epoch": train_loss_epoch, "epoch": self.current_epoch},
            step=self.global_step,
        )

        if hasattr(self.model, "on_train_epoch_end"):
            self.model.on_train_epoch_end()
        self._call_callbacks("on_train_epoch_end", self)

        # Step epoch-interval schedulers (e.g. StepLR) once per epoch.
        for sch in self._schedulers:
            if not is_one_cycle(sch):
                sch.step()

    # ------------------------------------------------------------------
    # Validation loop
    # ------------------------------------------------------------------
    def validate(self, val_loader):
        if val_loader is None:
            return

        self.num_val_batches = (
            len(val_loader) if hasattr(val_loader, "__len__") else None
        )

        self._call_callbacks("on_validation_start", self)
        self.model.eval()

        if hasattr(self.model, "on_validation_epoch_start"):
            self.model.on_validation_epoch_start()
        self._call_callbacks("on_validation_epoch_start", self)

        total_val_loss = None
        num_val_batches = 0
        in_flight = deque()

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                batch = self._move_batch_to_device(batch)

                self._call_callbacks(
                    "on_validation_batch_start", self, batch, batch_idx
                )

                outputs = self.model.val_step(
                    batch, self.current_epoch, self.global_step
                )
                # Accumulate on the device: a per-batch float() would force a
                # GPU-to-CPU sync in every iteration.
                val_loss = outputs["val_loss"]
                if not torch.is_tensor(val_loss):
                    val_loss = torch.tensor(val_loss, device=self.device)
                total_val_loss = (
                    val_loss if total_val_loss is None else (total_val_loss + val_loss)
                )
                num_val_batches += 1

                self._call_callbacks(
                    "on_validation_batch_end", self, batch, batch_idx, outputs
                )

                if self.device.type == "cuda":
                    done = torch.cuda.Event()
                    done.record(torch.cuda.current_stream(self.device))
                    in_flight.append(done)
                    if len(in_flight) > 2:
                        in_flight.popleft().synchronize()

        if total_val_loss is None or num_val_batches == 0:
            mean_val_loss = float("nan")
        else:
            mean_val_loss = (total_val_loss / num_val_batches).item()

        if self.world_size > 1:
            mean_tensor = torch.tensor(mean_val_loss, device=self.device)
            dist.all_reduce(mean_tensor, op=dist.ReduceOp.SUM)
            mean_tensor /= self.world_size
            mean_val_loss = mean_tensor.item()

        self.callback_metrics["val_loss_epoch"] = mean_val_loss
        self._log_metrics(
            {"val_loss_epoch": mean_val_loss, "epoch": self.current_epoch},
            step=self.global_step,
        )

        if hasattr(self.model, "on_validation_epoch_end"):
            self.model.on_validation_epoch_end()
        self._call_callbacks("on_validation_epoch_end", self)
        self._call_callbacks("on_validation_end", self)

        return {"val_loss_epoch": mean_val_loss}

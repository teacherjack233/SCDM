from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
from torch import nn
from torch.optim import Adam

from .config import SpikingTrainConfig
from .data import TaskBundle
from .graph import SpikingDynamicExpansionGraph, SpikingExpansionDecision
from .losses import flatten_images
from .metrics import reconstruction_report
from .nodes import SpikingBaseNode, SpikingSpecificNode


@dataclass
class SpikingTaskHistory:
    task_id: int
    task_name: str
    node_name: str
    node_kind: str
    decision: SpikingExpansionDecision
    reference_bound: float
    losses: list[float] = field(default_factory=list)


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")
    return slug or "run"


def _json_ready(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def log_expansion_event(config: SpikingTrainConfig, event: str, **payload: Any) -> Path | None:
    if not config.expansion_log_path:
        return None
    path = Path(config.expansion_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **payload,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_ready(record), ensure_ascii=False) + "\n")
    return path


def _checkpoint_name(
    config: SpikingTrainConfig,
    task_id: int | None,
    task_name: str | None,
    epoch: int | None,
    stage: str,
) -> str:
    prefix = _safe_slug(config.run_name or "spiking-cugm")
    if stage == "final":
        return f"{prefix}-final.pth"
    task_part = f"task{task_id:02d}-{_safe_slug(task_name or 'task')}"
    if epoch is None:
        return f"{prefix}-{task_part}-{_safe_slug(stage)}.pth"
    if stage == "epoch":
        return f"{prefix}-{task_part}-epoch{epoch:04d}.pth"
    return f"{prefix}-{task_part}-{_safe_slug(stage)}-epoch{epoch:04d}.pth"


def save_training_checkpoint(
    model: SpikingDynamicExpansionGraph,
    config: SpikingTrainConfig,
    task_id: int | None = None,
    task_name: str | None = None,
    epoch: int | None = None,
    stage: str = "epoch",
    history: list[SpikingTaskHistory] | None = None,
) -> Path | None:
    if not config.checkpoint_dir:
        return None
    path = Path(config.checkpoint_dir) / _checkpoint_name(
        config,
        task_id=task_id,
        task_name=task_name,
        epoch=epoch,
        stage=stage,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "records": model.records,
            "adjacency": model.adjacency.detach().cpu(),
            "model_config": model.config,
            "train_config": config,
            "task_id": task_id,
            "task_name": task_name,
            "epoch": epoch,
            "stage": stage,
            "history": history or [],
        },
        path,
    )
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _batch_x(batch, device: torch.device, dynamic_binarization: bool) -> torch.Tensor:
    x = batch[0] if isinstance(batch, (tuple, list)) else batch
    x = flatten_images(x).to(device)
    if dynamic_binarization:
        x = torch.bernoulli(x.clamp(0.0, 1.0))
    return x


def _parameters_for(node: SpikingBaseNode | SpikingSpecificNode) -> list[nn.Parameter]:
    return [param for param in node.parameters() if param.requires_grad]


def _infer_image_shape(input_dim: int) -> tuple[int, int, int] | None:
    side = int(math.sqrt(input_dim))
    if side * side == input_dim:
        return 1, side, side
    if input_dim % 3 == 0:
        side = int(math.sqrt(input_dim // 3))
        if side * side * 3 == input_dim:
            return 3, side, side
    return None


@torch.no_grad()
def save_reconstruction_grid(
    node: SpikingBaseNode | SpikingSpecificNode,
    sample_x: torch.Tensor,
    config: SpikingTrainConfig,
    task_id: int,
    task_name: str,
    epoch: int,
) -> Path | None:
    if not config.output_dir:
        return None
    image_shape = _infer_image_shape(sample_x.shape[1])
    if image_shape is None:
        return None
    try:
        from torchvision.utils import save_image
    except ImportError:
        return None

    node.eval()
    sample_count = min(config.visualization_samples, sample_x.shape[0])
    x = sample_x[:sample_count]
    recon = node.reconstruct(x)
    comparison = torch.cat([x, recon], dim=0).view(-1, *image_shape).clamp(0.0, 1.0)
    out_dir = Path(config.output_dir) / "reconstructions"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in task_name)
    path = out_dir / f"task{task_id:02d}_{safe_name}_epoch{epoch:04d}.png"
    save_image(comparison.cpu(), path, nrow=sample_count)
    node.train()
    return path


def train_node(
    node: SpikingBaseNode | SpikingSpecificNode,
    loader: Iterable,
    config: SpikingTrainConfig,
    device: torch.device,
    task_id: int,
    task_name: str,
    checkpoint_callback: Callable[[int], None] | None = None,
) -> list[float]:
    optimizer = Adam(_parameters_for(node), lr=config.lr, eps=1e-4)
    losses: list[float] = []
    step = 0
    node.train()
    sample_batch: torch.Tensor | None = None
    for epoch in range(config.epochs):
        if hasattr(node, "update_p"):
            node.update_p(
                epoch,
                config.epochs,
                start=config.schedule_start,
                end=config.schedule_end,
            )
        epoch_start = time.time()
        epoch_losses: list[float] = []
        epoch_bounds: list[float] = []
        epoch_recons: list[float] = []
        epoch_ann_mses: list[float] = []
        epoch_ann_bces: list[float] = []
        epoch_dist: list[float] = []
        epoch_rates: list[float] = []
        for batch in loader:
            step += 1
            x = _batch_x(batch, device, config.dynamic_binarization)
            if sample_batch is None:
                sample_batch = x.detach().clone()
            result = node.bound(
                x,
                beta=config.mmd_weight,
                scheduled=config.scheduled_sampling,
            )
            loss = result["loss"] + config.spike_rate_weight * result["spike_rate"].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_value = loss.detach().item()
            bound_value = result["bound"].detach().mean().item()
            losses.append(loss_value)
            epoch_losses.append(loss_value)
            epoch_bounds.append(bound_value)
            epoch_recons.append(result["reconstruction_loss"].mean().item())
            epoch_ann_mses.append(result["ann_mse"].mean().item())
            epoch_ann_bces.append(result["ann_bce"].mean().item())
            epoch_dist.append(result["distance_loss"].mean().item())
            epoch_rates.append(result["spike_rate"].mean().item())
            if config.log_every and step % config.log_every == 0:
                print(
                    f"spiking task={task_id}:{task_name} "
                    f"epoch={epoch + 1}/{config.epochs} step={step} "
                    f"loss={loss_value:.4f} bound={bound_value:.4f} "
                    f"fsvae_recon_per_pixel={epoch_recons[-1]:.4f} "
                    f"paper_mse={epoch_ann_mses[-1]:.4f} "
                    f"ann_bce={epoch_ann_bces[-1]:.4f} mmd={epoch_dist[-1]:.4f} "
                    f"rate={epoch_rates[-1]:.4f} p={getattr(node, 'p', 0.0):.3f}"
                )
        avg_loss = sum(epoch_losses) / max(1, len(epoch_losses))
        avg_bound = sum(epoch_bounds) / max(1, len(epoch_bounds))
        avg_recon = sum(epoch_recons) / max(1, len(epoch_recons))
        avg_ann_mse = sum(epoch_ann_mses) / max(1, len(epoch_ann_mses))
        avg_ann_bce = sum(epoch_ann_bces) / max(1, len(epoch_ann_bces))
        avg_dist = sum(epoch_dist) / max(1, len(epoch_dist))
        avg_rate = sum(epoch_rates) / max(1, len(epoch_rates))
        print(
            f"spiking task={task_id}:{task_name} epoch={epoch + 1}/{config.epochs} "
            f"avg_loss={avg_loss:.4f} avg_bound={avg_bound:.4f} "
            f"avg_fsvae_recon_per_pixel={avg_recon:.4f} avg_paper_mse={avg_ann_mse:.4f} "
            f"avg_ann_bce={avg_ann_bce:.4f} avg_mmd={avg_dist:.4f} "
            f"avg_rate={avg_rate:.4f} p={getattr(node, 'p', 0.0):.3f} "
            f"time={time.time() - epoch_start:.2f}s"
        )
        should_visualize = (
            sample_batch is not None
            and config.visualize_every > 0
            and ((epoch + 1) % config.visualize_every == 0 or epoch + 1 == config.epochs)
        )
        if should_visualize:
            path = save_reconstruction_grid(
                node,
                sample_batch,
                config,
                task_id=task_id,
                task_name=task_name,
                epoch=epoch + 1,
            )
            if path is not None:
                print(f"  saved spiking reconstruction grid: {path}")
        should_checkpoint = (
            checkpoint_callback is not None
            and config.checkpoint_every > 0
            and ((epoch + 1) % config.checkpoint_every == 0 or epoch + 1 == config.epochs)
        )
        if should_checkpoint:
            checkpoint_callback(epoch + 1)
    return losses


def train_lifelong(
    model: SpikingDynamicExpansionGraph,
    tasks: list[TaskBundle],
    config: SpikingTrainConfig,
) -> list[SpikingTaskHistory]:
    set_seed(config.seed)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    history: list[SpikingTaskHistory] = []
    if config.expansion_log_path:
        log_path = Path(config.expansion_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")
    log_expansion_event(
        config,
        "run_start",
        run_name=config.run_name,
        task_count=len(tasks),
        task_names=[task.name for task in tasks],
        checkpoint_dir=config.checkpoint_dir,
        checkpoint_every=config.checkpoint_every,
    )

    for task_id, task in enumerate(tasks, start=1):
        node, decision = model.add_task_node(
            task_id=task_id,
            probe_loader=task.train,
            threshold=config.threshold,
            device=device,
            adaptive=config.adaptive_edges,
            max_probe_batches=config.max_probe_batches,
        )
        model.freeze_past_nodes(node)
        print(
            f"[spiking task {task_id}: {task.name}] build {decision.kind} node "
            f"{getattr(node, 'name', task_id)}"
        )
        if decision.scores.numel():
            print(
                "  novelty="
                + ", ".join(f"{value:.4f}" for value in decision.scores.tolist())
                + " weights="
                + ", ".join(f"{value:.4f}" for value in decision.weights.tolist())
            )
        log_expansion_event(
            config,
            "node_created",
            task_id=task_id,
            task_name=task.name,
            node_name=getattr(node, "name", str(task_id)),
            node_kind=decision.kind,
            threshold=decision.threshold,
            novelty_scores=decision.scores,
            edge_weights=decision.weights,
            adjacency=model.adjacency.detach().cpu(),
        )

        def checkpoint_epoch(epoch: int) -> None:
            path = save_training_checkpoint(
                model,
                config,
                task_id=task_id,
                task_name=task.name,
                epoch=epoch,
                stage="epoch",
                history=history,
            )
            if path is not None:
                print(f"  saved spiking checkpoint: {path}")
                log_expansion_event(
                    config,
                    "checkpoint_saved",
                    task_id=task_id,
                    task_name=task.name,
                    node_name=getattr(node, "name", str(task_id)),
                    node_kind=decision.kind,
                    epoch=epoch,
                    stage="epoch",
                    path=path,
                )

        losses = train_node(
            node,
            task.train,
            config,
            device,
            task_id=task_id,
            task_name=task.name,
            checkpoint_callback=checkpoint_epoch,
        )
        reference = model.update_reference_bound(
            node,
            task.train,
            device=device,
            max_batches=config.max_probe_batches,
        )
        log_expansion_event(
            config,
            "reference_bound_updated",
            task_id=task_id,
            task_name=task.name,
            node_name=getattr(node, "name", str(task_id)),
            node_kind=decision.kind,
            reference_bound=reference,
        )
        history.append(
            SpikingTaskHistory(
                task_id=task_id,
                task_name=task.name,
                node_name=getattr(node, "name", str(task_id)),
                node_kind=decision.kind,
                decision=decision,
                reference_bound=reference,
                losses=losses,
            )
        )
        path = save_training_checkpoint(
            model,
            config,
            task_id=task_id,
            task_name=task.name,
            epoch=config.epochs,
            stage="complete",
            history=history,
        )
        if path is not None:
            print(f"  saved task-complete checkpoint: {path}")
            log_expansion_event(
                config,
                "checkpoint_saved",
                task_id=task_id,
                task_name=task.name,
                node_name=getattr(node, "name", str(task_id)),
                node_kind=decision.kind,
                epoch=config.epochs,
                stage="complete",
                path=path,
            )
        log_expansion_event(
            config,
            "task_complete",
            task_id=task_id,
            task_name=task.name,
            node_name=getattr(node, "name", str(task_id)),
            node_kind=decision.kind,
            reference_bound=reference,
            loss_count=len(losses),
            loss_last=losses[-1] if losses else None,
        )
    log_expansion_event(config, "run_complete", node_count=len(model.records))
    return history


@torch.no_grad()
def evaluate_lifelong(
    model: SpikingDynamicExpansionGraph,
    tasks: list[TaskBundle],
    config: SpikingTrainConfig,
) -> dict[str, dict[str, float]]:
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    results: dict[str, dict[str, float]] = {}
    for task in tasks:
        bounds: list[torch.Tensor] = []
        reals: list[torch.Tensor] = []
        reconstructions: list[torch.Tensor] = []
        selections: list[torch.Tensor] = []
        for batch in task.test:
            x = _batch_x(batch, device, dynamic_binarization=False)
            recon, selected = model.reconstruct_selected(x)
            _, bound = model.select_component(x)
            bounds.append(bound.cpu())
            reals.append(x.cpu())
            reconstructions.append(recon.cpu())
            selections.append(selected.cpu())
        real = torch.cat(reals)
        reconstruction = torch.cat(reconstructions)
        report = reconstruction_report(real, reconstruction)
        report["bound"] = torch.cat(bounds).mean().item()
        selected_all = torch.cat(selections)
        for index, record in enumerate(model.records):
            report[f"select_{record.name}"] = (selected_all == index).float().mean().item()
        results[task.name] = report
    if results:
        macro_keys = ("mse", "bce", "ssim", "psnr", "bound")
        results["Average"] = {
            key: sum(report[key] for report in results.values() if key in report)
            / max(1, sum(1 for report in results.values() if key in report))
            for key in macro_keys
        }
    return results

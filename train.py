from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from scdm import (
    PRESET_ALIASES,
    PRESETS,
    SpikingDynamicExpansionGraph,
    SpikingModelConfig,
    SpikingTrainConfig,
    build_benchmark,
    get_preset,
)
from scdm.training import (
    evaluate_lifelong,
    log_expansion_event,
    save_training_checkpoint,
    train_lifelong,
)


def _optional_bool(parser: argparse.ArgumentParser, name: str, dest: str, help_text: str) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=dest, action="store_true", default=None, help=help_text)
    group.add_argument(f"--no-{name}", dest=dest, action="store_false", help=f"Disable {help_text}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train SCDM, a spiking continual dynamic mixture model, "
            "with legacy CUGM experiment presets."
        )
    )
    parser.add_argument("--list-presets", action="store_true", help="Print available presets and exit.")
    parser.add_argument("--preset", default="split-mnist-spiking")
    parser.add_argument("--benchmark", default=None, help="Override the benchmark implied by --preset.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--download", dest="download", action="store_true", default=True)
    parser.add_argument("--no-download", dest="download", action="store_false")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--mmd-weight", type=float, default=None)
    parser.add_argument("--spike-rate-weight", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--backbone", choices=["auto", "mlp", "conv32"], default="auto")
    parser.add_argument("--input-dim", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--lif-threshold", type=float, default=0.2)
    parser.add_argument("--membrane-decay", type=float, default=0.25)
    parser.add_argument("--surrogate-width", type=float, default=0.5)
    parser.add_argument("--psp-tau", type=float, default=2.0)
    parser.add_argument("--poisson-input", action="store_true")
    parser.add_argument("--schedule-start", type=float, default=0.1)
    parser.add_argument("--schedule-end", type=float, default=0.3)
    _optional_bool(parser, "scheduled-sampling", "scheduled_sampling", "scheduled sampling")
    _optional_bool(parser, "adaptive-edges", "adaptive_edges", "adaptive edge weights")
    _optional_bool(parser, "dynamic-binarization", "dynamic_binarization", "dynamic binarization")
    parser.add_argument("--max-probe-batches", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--visualize-every", type=int, default=25)
    parser.add_argument("--visualization-samples", type=int, default=16)
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory for periodic .pth checkpoints. Defaults to <output-dir>/checkpoints.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="Save a readable .pth checkpoint every N epochs. Use 0 to disable periodic saves.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Readable prefix for checkpoint filenames. Defaults to the preset name.",
    )
    parser.add_argument(
        "--expansion-log",
        default=None,
        help="JSONL log for node creation/expansion events. Defaults to <output-dir>/expansion.log.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--checkpoint", default="", help="Optional extra final checkpoint path.")
    return parser.parse_args()


def _choose(value: Any, fallback: Any) -> Any:
    return fallback if value is None else value


def _print_presets() -> None:
    for name in sorted(PRESETS):
        preset = PRESETS[name]
        legacy_threshold = (
            "none" if preset.legacy_ann_threshold is None else f"{preset.legacy_ann_threshold:g}"
        )
        print(
            f"{name}: benchmark={preset.benchmark}, backbone={preset.backbone}, "
            f"spiking_objective={preset.spiking_objective}, "
            f"legacy_ann_objective={preset.legacy_ann_objective}, "
            f"legacy_ann_samples={preset.legacy_ann_n_samples}, "
            f"legacy_ann_threshold={legacy_threshold}"
        )
        print(f"  {preset.description}")
    print("\nDeprecated legacy ANN-name aliases:")
    for alias, canonical in sorted(PRESET_ALIASES.items()):
        print(f"  {alias} -> {canonical}")


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _history_summary(history) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for item in history:
        losses = [float(loss) for loss in item.losses]
        summary.append(
            {
                "task_id": item.task_id,
                "task_name": item.task_name,
                "node_name": item.node_name,
                "node_kind": item.node_kind,
                "reference_bound": float(item.reference_bound),
                "decision": {
                    "kind": item.decision.kind,
                    "threshold": float(item.decision.threshold),
                    "scores": item.decision.scores.detach().cpu().tolist(),
                    "weights": item.decision.weights.detach().cpu().tolist(),
                },
                "loss_count": len(losses),
                "loss_mean": sum(losses) / len(losses) if losses else None,
                "loss_last": losses[-1] if losses else None,
            }
        )
    return summary


def main() -> None:
    args = parse_args()
    if args.list_presets:
        _print_presets()
        return

    preset = get_preset(args.preset)
    if args.preset != preset.name:
        print(
            f"preset alias '{args.preset}' resolved to '{preset.name}'. "
            "This SNN runner uses PSP-MMD, not ANN ELBO/IWELBO."
        )
    benchmark = args.benchmark or preset.benchmark
    batch_size = _choose(args.batch_size, preset.batch_size)
    output_dir = args.output_dir or str(Path("outputs") / preset.name)

    train_config = SpikingTrainConfig(
        epochs=_choose(args.epochs, preset.epochs),
        batch_size=batch_size,
        lr=_choose(args.lr, preset.lr),
        mmd_weight=_choose(args.mmd_weight, preset.mmd_weight),
        spike_rate_weight=args.spike_rate_weight,
        scheduled_sampling=(
            True if args.scheduled_sampling is None else args.scheduled_sampling
        ),
        schedule_start=args.schedule_start,
        schedule_end=args.schedule_end,
        threshold=_choose(args.threshold, preset.threshold),
        adaptive_edges=(
            preset.adaptive_edges if args.adaptive_edges is None else args.adaptive_edges
        ),
        dynamic_binarization=(
            preset.dynamic_binarization
            if args.dynamic_binarization is None
            else args.dynamic_binarization
        ),
        max_probe_batches=args.max_probe_batches,
        log_every=args.log_every,
        output_dir=output_dir,
        visualize_every=args.visualize_every,
        visualization_samples=args.visualization_samples,
        checkpoint_dir=args.checkpoint_dir or str(Path(output_dir) / "checkpoints"),
        checkpoint_every=args.checkpoint_every,
        expansion_log_path=args.expansion_log or str(Path(output_dir) / "expansion.log"),
        run_name=args.run_name or preset.name,
        device=args.device,
        seed=args.seed,
    )

    tasks = build_benchmark(
        benchmark,
        root=args.data_root,
        batch_size=batch_size,
        download=args.download,
    )
    first_batch = next(iter(tasks[0].train))[0]
    inferred_input_dim = first_batch.flatten(start_dim=1).shape[1]
    input_dim = args.input_dim or inferred_input_dim
    if input_dim != inferred_input_dim:
        raise ValueError(
            f"--input-dim={input_dim} does not match benchmark tensor dim {inferred_input_dim}."
        )
    if args.backbone == "auto":
        backbone = preset.backbone
    else:
        backbone = args.backbone
    image_channels = 3 if input_dim == 3 * 32 * 32 else preset.image_channels
    image_size = 32 if input_dim == image_channels * 32 * 32 else preset.image_size
    model_config = SpikingModelConfig(
        input_dim=input_dim,
        hidden_dim=_choose(args.hidden_dim, preset.hidden_dim),
        latent_dim=_choose(args.latent_dim, preset.latent_dim),
        backbone=backbone,
        image_channels=image_channels,
        image_size=image_size,
        n_steps=_choose(args.n_steps, preset.n_steps),
        k=_choose(args.k, preset.k),
        threshold=args.lif_threshold,
        membrane_decay=args.membrane_decay,
        surrogate_width=args.surrogate_width,
        psp_tau=args.psp_tau,
        direct_input=not args.poisson_input,
    )

    resolved = {
        "preset": preset.to_dict(),
        "benchmark": benchmark,
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "tasks": [task.name for task in tasks],
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.json").write_text(
        json.dumps(resolved, indent=2),
        encoding="utf-8",
    )

    print(f"preset={preset.name} benchmark={benchmark}")
    print(f"tasks={', '.join(task.name for task in tasks)}")
    print(
        "legacy CUGM reference: "
        f"ann_objective={preset.legacy_ann_objective}, "
        f"ann_n_samples={preset.legacy_ann_n_samples}, "
        f"ann_threshold={preset.legacy_ann_threshold}, "
        f"eval_samples={preset.eval_samples_reference}"
    )
    print(
        "spiking run: "
        f"objective={preset.spiking_objective}, "
        f"epochs={train_config.epochs}, batch_size={train_config.batch_size}, "
        f"lr={train_config.lr}, threshold={train_config.threshold}, "
        f"backbone={model_config.backbone}, input_dim={model_config.input_dim}, "
        f"hidden={model_config.hidden_dim}, "
        f"latent={model_config.latent_dim}, n_steps={model_config.n_steps}, k={model_config.k}"
    )

    model = SpikingDynamicExpansionGraph(model_config)
    history = train_lifelong(model, tasks, train_config)
    results = evaluate_lifelong(model, tasks, train_config)
    final_checkpoint = save_training_checkpoint(
        model,
        train_config,
        stage="final",
        history=history,
    )
    if final_checkpoint is not None:
        log_expansion_event(
            train_config,
            "checkpoint_saved",
            stage="final",
            path=final_checkpoint,
        )
    (out_dir / "evaluation.json").write_text(
        json.dumps(_json_ready(results), indent=2),
        encoding="utf-8",
    )
    (out_dir / "expansion_history.json").write_text(
        json.dumps(_json_ready(_history_summary(history)), indent=2),
        encoding="utf-8",
    )

    print("\nSpiking expansion history")
    for item in history:
        print(
            f"task={item.task_id}:{item.task_name} node={item.node_name} "
            f"type={item.node_kind} reference_bound={item.reference_bound:.4f}"
        )

    print("\nSpiking evaluation")
    for task_name, report in results.items():
        compact = ", ".join(f"{key}={value:.4f}" for key, value in report.items())
        print(f"{task_name}: {compact}")
    print(f"\nsaved evaluation to {out_dir / 'evaluation.json'}")
    print(f"saved expansion history to {out_dir / 'expansion_history.json'}")
    if train_config.expansion_log_path:
        print(f"saved expansion log to {train_config.expansion_log_path}")
    if final_checkpoint is not None:
        print(f"saved final checkpoint to {final_checkpoint}")

    if args.checkpoint:
        path = Path(args.checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "records": model.records,
                "adjacency": model.adjacency,
                "model_config": model_config,
                "train_config": train_config,
                "preset": preset.to_dict(),
                "benchmark": benchmark,
                "history": history,
                "results": results,
            },
            path,
        )
        print(f"saved spiking checkpoint to {path}")


if __name__ == "__main__":
    main()

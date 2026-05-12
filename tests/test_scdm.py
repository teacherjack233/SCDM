from __future__ import annotations

import json

import torch
from torch.utils.data import DataLoader, TensorDataset

from scdm import PRESETS, SpikingDynamicExpansionGraph, SpikingModelConfig
from scdm.config import SpikingTrainConfig
from scdm.data import TaskBundle, _dataset_to_tensors, build_benchmark
from scdm.metrics import reconstruction_report
from scdm.training import evaluate_lifelong, train_lifelong


def _loader(x: torch.Tensor) -> DataLoader:
    return DataLoader(TensorDataset(x, torch.zeros(x.shape[0]).long()), batch_size=3)


def _dummy_task(name: str, dim: int = 16) -> TaskBundle:
    x = torch.rand(6, dim)
    return TaskBundle(name, _loader(x), _loader(x))


def test_presets_cover_legacy_cugm_experiments() -> None:
    expected = {
        "split-mnist-spiking",
        "split-fashion-spiking",
        "cugm-cross-domain",
        "cofmi",
        "msfir",
        "cifar10",
        "split-cifar10",
    }
    assert expected.issubset(PRESETS)
    assert PRESETS["split-mnist-spiking"].spiking_objective == "psp_mmd"
    assert PRESETS["split-fashion-spiking"].legacy_ann_n_samples == 50
    assert PRESETS["cofmi"].benchmark == "cofmi"


def test_every_preset_benchmark_routes_to_task_builder(monkeypatch) -> None:
    import scdm.data as data_mod

    def fake_split_class_tasks(root, dataset_name, batch_size, download=False, **kwargs):
        return [_dummy_task(f"{dataset_name}-0-1")]

    def fake_single_dataset_task(
        root,
        dataset_name,
        batch_size,
        download=False,
        task_name=None,
        **kwargs,
    ):
        return _dummy_task(task_name or dataset_name)

    def fake_cross_domain_tasks(root, batch_size, download=False):
        return [_dummy_task(name) for name in ("mnist", "fashion", "inverse-mnist")]

    def fake_cofmi_tasks(root, batch_size, download=False, four_task_order=False, **kwargs):
        names = ("mnist", "fashion", "caltech101", "omniglot") if four_task_order else (
            "caltech101",
            "omniglot",
            "fashion",
            "mnist",
            "inverse-fashion",
        )
        return [_dummy_task(name) for name in names]

    def fake_msfir_tasks(
        root,
        batch_size,
        download=False,
        include_cifar=False,
        legacy_inverse_mnist=False,
    ):
        names = ["mnist32", "svhn", "fashion32", "inverse-fashion32"]
        names.append("inverse-mnist32" if legacy_inverse_mnist else "rotated-mnist32")
        if include_cifar:
            names.append("cifar10")
        return [_dummy_task(name) for name in names]

    monkeypatch.setattr(data_mod, "split_class_tasks", fake_split_class_tasks)
    monkeypatch.setattr(data_mod, "single_dataset_task", fake_single_dataset_task)
    monkeypatch.setattr(data_mod, "cugm_cross_domain_tasks", fake_cross_domain_tasks)
    monkeypatch.setattr(data_mod, "cofmi_tasks", fake_cofmi_tasks)
    monkeypatch.setattr(data_mod, "msfir_tasks", fake_msfir_tasks)

    for preset in PRESETS.values():
        tasks = build_benchmark(preset.benchmark, root="unused", batch_size=2, download=False)
        assert tasks, preset.name
        assert all(task.train.batch_size == 3 for task in tasks)


def test_dataset_tensor_conversion_handles_cifar_style_rgb() -> None:
    class DummyCifar:
        data = torch.randint(0, 255, (4, 32, 32, 3), dtype=torch.uint8)
        targets = [0, 1, 2, 3]

    x, y = _dataset_to_tensors(DummyCifar(), classes=(0, 1), image_size=32, channels=3)
    assert x.shape == (2, 3 * 32 * 32)
    assert y.tolist() == [0, 1]
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_reconstruction_report_uses_paper_mse_scale() -> None:
    x = torch.zeros(2, 16)
    recon = torch.ones(2, 16)
    report = reconstruction_report(x, recon)
    assert report["mse"] == 16.0
    assert torch.isfinite(torch.tensor(report["ssim"]))
    assert torch.isfinite(torch.tensor(report["psnr"]))


def test_spiking_graph_smoke_builds_specific_node() -> None:
    config = SpikingModelConfig(input_dim=16, hidden_dim=8, latent_dim=4, n_steps=4, k=3)
    graph = SpikingDynamicExpansionGraph(config)
    loader1 = _loader(torch.rand(6, 16))
    loader2 = _loader(torch.rand(6, 16))
    device = torch.device("cpu")

    node1, decision1 = graph.add_task_node(
        task_id=1,
        probe_loader=loader1,
        threshold=0.05,
        device=device,
    )
    graph.freeze_past_nodes(node1)
    graph.update_reference_bound(node1, loader1, device=device)

    node2, decision2 = graph.add_task_node(
        task_id=2,
        probe_loader=loader2,
        threshold=100.0,
        device=device,
    )
    graph.freeze_past_nodes(node2)
    assert decision1.kind == "base"
    assert decision2.kind == "specific"
    assert graph.adjacency.shape == (2, 2)


def test_conv32_spiking_base_forward_is_finite() -> None:
    config = SpikingModelConfig(
        input_dim=3 * 32 * 32,
        hidden_dim=8,
        latent_dim=4,
        n_steps=4,
        k=3,
        backbone="conv32",
        image_channels=3,
        image_size=32,
        conv_channels=(4, 8, 16, 32),
    )
    node = SpikingDynamicExpansionGraph(config)._add_base_node(task_id=1)
    x = torch.rand(2, 3 * 32 * 32)
    out = node.bound(x)
    recon = node.reconstruct(x)
    assert out["loss"].isfinite()
    assert out["bound"].shape == (2,)
    assert recon.shape == x.shape


def test_lifelong_training_smoke() -> None:
    torch.manual_seed(3)
    task_a = torch.rand(6, 16)
    task_b = torch.rand(6, 16)
    tasks = [
        TaskBundle("a", _loader(task_a), _loader(task_a)),
        TaskBundle("b", _loader(task_b), _loader(task_b)),
    ]
    config = SpikingTrainConfig(
        epochs=1,
        batch_size=3,
        lr=1e-3,
        threshold=100.0,
        device="cpu",
        log_every=0,
        output_dir="",
        max_probe_batches=1,
        scheduled_sampling=False,
    )
    graph = SpikingDynamicExpansionGraph(
        SpikingModelConfig(input_dim=16, hidden_dim=8, latent_dim=4, n_steps=4, k=3)
    )
    history = train_lifelong(graph, tasks, config)
    assert [item.node_kind for item in history] == ["base", "specific"]
    results = evaluate_lifelong(graph, tasks, config)
    assert set(results) == {"a", "b", "Average"}
    for task_name in ("a", "b", "Average"):
        for metric in ("mse", "bce", "ssim", "psnr", "bound"):
            assert metric in results[task_name]
            assert torch.isfinite(torch.tensor(results[task_name][metric]))
    assert any(key.startswith("select_") for key in results["a"])


def test_training_writes_readable_checkpoints(tmp_path) -> None:
    torch.manual_seed(5)
    task_x = torch.rand(6, 16)
    tasks = [TaskBundle("tiny task", _loader(task_x), _loader(task_x))]
    config = SpikingTrainConfig(
        epochs=1,
        batch_size=3,
        lr=1e-3,
        threshold=100.0,
        device="cpu",
        log_every=0,
        output_dir="",
        max_probe_batches=1,
        scheduled_sampling=False,
        checkpoint_dir=str(tmp_path),
        checkpoint_every=1,
        run_name="smoke run",
    )
    graph = SpikingDynamicExpansionGraph(
        SpikingModelConfig(input_dim=16, hidden_dim=8, latent_dim=4, n_steps=4, k=3)
    )
    train_lifelong(graph, tasks, config)
    checkpoint_names = sorted(path.name for path in tmp_path.glob("*.pth"))
    assert "smoke-run-task01-tiny-task-epoch0001.pth" in checkpoint_names
    assert "smoke-run-task01-tiny-task-complete-epoch0001.pth" in checkpoint_names
    assert all((tmp_path / name).stat().st_size > 0 for name in checkpoint_names)


def test_training_logs_node_expansion_process(tmp_path) -> None:
    torch.manual_seed(7)
    task_a = torch.rand(6, 16)
    task_b = torch.rand(6, 16)
    tasks = [
        TaskBundle("alpha task", _loader(task_a), _loader(task_a)),
        TaskBundle("beta task", _loader(task_b), _loader(task_b)),
    ]
    log_path = tmp_path / "expansion.log"
    config = SpikingTrainConfig(
        epochs=1,
        batch_size=3,
        lr=1e-3,
        threshold=100.0,
        device="cpu",
        log_every=0,
        output_dir="",
        max_probe_batches=1,
        scheduled_sampling=False,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        checkpoint_every=1,
        expansion_log_path=str(log_path),
        run_name="logged run",
    )
    graph = SpikingDynamicExpansionGraph(
        SpikingModelConfig(input_dim=16, hidden_dim=8, latent_dim=4, n_steps=4, k=3)
    )

    train_lifelong(graph, tasks, config)

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    events = [record["event"] for record in records]
    assert events[0] == "run_start"
    assert events[-1] == "run_complete"
    assert events.count("node_created") == 2
    assert events.count("reference_bound_updated") == 2
    assert events.count("task_complete") == 2
    assert any(
        record["event"] == "node_created"
        and record["task_name"] == "beta task"
        and record["node_kind"] == "specific"
        and record["edge_weights"]
        for record in records
    )
    assert any(
        record["event"] == "checkpoint_saved"
        and record["stage"] == "complete"
        and record["path"].endswith("logged-run-task02-beta-task-complete-epoch0001.pth")
        for record in records
    )

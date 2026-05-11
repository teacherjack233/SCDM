from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from urllib.request import urlretrieve

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TaskBundle:
    name: str
    train: DataLoader
    test: DataLoader


def _require_torchvision():
    try:
        from torchvision import datasets
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for MNIST/Fashion/CIFAR/SVHN benchmarks."
        ) from exc
    return datasets


def _vision_dataset(
    root: str | Path,
    name: str,
    train: bool,
    download: bool,
):
    datasets = _require_torchvision()
    normalized = name.lower().replace("_", "-")
    if normalized in {"mnist", "m"}:
        return datasets.MNIST(root=str(root), train=train, download=download)
    if normalized in {"fashion", "fashion-mnist", "fmnist"}:
        return datasets.FashionMNIST(root=str(root), train=train, download=download)
    if normalized in {"cifar", "cifar10", "cifar-10"}:
        return datasets.CIFAR10(root=str(root), train=train, download=download)
    if normalized == "svhn":
        split = "train" if train else "test"
        return datasets.SVHN(root=str(root), split=split, download=download)
    raise ValueError(f"Unsupported torchvision dataset: {name}")


def _targets_for(dataset) -> torch.Tensor:
    if hasattr(dataset, "targets"):
        return torch.as_tensor(dataset.targets).long()
    if hasattr(dataset, "labels"):
        return torch.as_tensor(dataset.labels).long()
    raise ValueError("Dataset does not expose targets or labels.")


def _raw_tensor_for(dataset) -> torch.Tensor:
    if not hasattr(dataset, "data"):
        raise ValueError("Dataset does not expose a raw .data tensor/array.")
    data = torch.as_tensor(dataset.data).float() / 255.0
    if data.ndim == 3:
        data = data.unsqueeze(1)
    elif data.ndim == 4 and data.shape[-1] in {1, 3}:
        data = data.permute(0, 3, 1, 2)
    return data


def _dataset_to_tensors(
    dataset,
    classes: Sequence[int] | None = None,
    invert: bool = False,
    rotate_180: bool = False,
    image_size: int | None = None,
    channels: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    data = _raw_tensor_for(dataset)
    targets = _targets_for(dataset)
    if classes is not None:
        mask = torch.zeros_like(targets, dtype=torch.bool)
        for label in classes:
            mask |= targets == label
        data = data[mask]
        targets = targets[mask]
    if rotate_180:
        data = torch.rot90(data, k=2, dims=(-2, -1))
    if invert:
        data = 1.0 - data
    if image_size is not None and data.shape[-2:] != (image_size, image_size):
        data = F.interpolate(
            data,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )
    if channels is not None and data.shape[1] != channels:
        if data.shape[1] == 1 and channels == 3:
            data = data.repeat(1, 3, 1, 1)
        elif data.shape[1] == 3 and channels == 1:
            data = data.mean(dim=1, keepdim=True)
        else:
            raise ValueError(f"Cannot convert {data.shape[1]} channels to {channels}.")
    return data.flatten(start_dim=1), targets


def make_loader(
    x: torch.Tensor,
    y: torch.Tensor | None = None,
    batch_size: int = 64,
    shuffle: bool = True,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    if y is None:
        y = torch.zeros(x.shape[0], dtype=torch.long)
    return DataLoader(
        TensorDataset(x.float(), y.long()),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


def split_class_tasks(
    root: str | Path,
    dataset_name: str,
    batch_size: int,
    download: bool = False,
    class_pairs: Sequence[Sequence[int]] = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)),
    image_size: int | None = None,
    channels: int | None = None,
) -> list[TaskBundle]:
    train_dataset = _vision_dataset(root, dataset_name, train=True, download=download)
    test_dataset = _vision_dataset(root, dataset_name, train=False, download=download)
    tasks: list[TaskBundle] = []
    for classes in class_pairs:
        train_x, train_y = _dataset_to_tensors(
            train_dataset,
            classes=classes,
            image_size=image_size,
            channels=channels,
        )
        test_x, test_y = _dataset_to_tensors(
            test_dataset,
            classes=classes,
            image_size=image_size,
            channels=channels,
        )
        task_name = f"{dataset_name}-{'-'.join(str(c) for c in classes)}"
        tasks.append(
            TaskBundle(
                task_name,
                make_loader(train_x, train_y, batch_size=batch_size, shuffle=True),
                make_loader(test_x, test_y, batch_size=batch_size, shuffle=False),
            )
        )
    return tasks


def single_dataset_task(
    root: str | Path,
    dataset_name: str,
    batch_size: int,
    download: bool = False,
    task_name: str | None = None,
    invert: bool = False,
    rotate_180: bool = False,
    image_size: int | None = None,
    channels: int | None = None,
) -> TaskBundle:
    train_dataset = _vision_dataset(root, dataset_name, train=True, download=download)
    test_dataset = _vision_dataset(root, dataset_name, train=False, download=download)
    train_x, train_y = _dataset_to_tensors(
        train_dataset,
        invert=invert,
        rotate_180=rotate_180,
        image_size=image_size,
        channels=channels,
    )
    test_x, test_y = _dataset_to_tensors(
        test_dataset,
        invert=invert,
        rotate_180=rotate_180,
        image_size=image_size,
        channels=channels,
    )
    return TaskBundle(
        task_name or dataset_name,
        make_loader(train_x, train_y, batch_size=batch_size, shuffle=True),
        make_loader(test_x, test_y, batch_size=batch_size, shuffle=False),
    )


def cugm_cross_domain_tasks(
    root: str | Path,
    batch_size: int,
    download: bool = False,
) -> list[TaskBundle]:
    """Legacy CUGM four-domain setup from ``GiveLifelongTasks_AcrossDomain``."""

    return [
        single_dataset_task(root, "mnist", batch_size, download, task_name="mnist"),
        single_dataset_task(root, "fashion", batch_size, download, task_name="fashion"),
        single_dataset_task(
            root,
            "mnist",
            batch_size,
            download,
            task_name="inverse-mnist",
            invert=True,
        ),
        single_dataset_task(
            root,
            "fashion",
            batch_size,
            download,
            task_name="inverse-fashion",
            invert=True,
        ),
    ]


def msfir_tasks(
    root: str | Path,
    batch_size: int,
    download: bool = False,
    include_cifar: bool = False,
    legacy_inverse_mnist: bool = False,
) -> list[TaskBundle]:
    """32x32 RGB cross-domain generation benchmark.

    The modern CUGM runner uses MNIST, SVHN, Fashion, inverse Fashion, and
    rotated MNIST. Some legacy TensorFlow utilities used inverse MNIST instead
    of rotated MNIST, and loaded CIFAR10 for related RGB experiments.
    """

    tasks = [
        single_dataset_task(
            root,
            "mnist",
            batch_size,
            download,
            task_name="mnist32",
            image_size=32,
            channels=3,
        ),
        single_dataset_task(
            root,
            "svhn",
            batch_size,
            download,
            task_name="svhn",
            image_size=32,
            channels=3,
        ),
        single_dataset_task(
            root,
            "fashion",
            batch_size,
            download,
            task_name="fashion32",
            image_size=32,
            channels=3,
        ),
        single_dataset_task(
            root,
            "fashion",
            batch_size,
            download,
            task_name="inverse-fashion32",
            invert=True,
            image_size=32,
            channels=3,
        ),
    ]
    if legacy_inverse_mnist:
        tasks.append(
            single_dataset_task(
                root,
                "mnist",
                batch_size,
                download,
                task_name="inverse-mnist32",
                invert=True,
                image_size=32,
                channels=3,
            )
        )
    else:
        tasks.append(
            single_dataset_task(
                root,
                "mnist",
                batch_size,
                download,
                task_name="rotated-mnist32",
                rotate_180=True,
                image_size=32,
                channels=3,
            )
        )
    if include_cifar:
        tasks.append(
            single_dataset_task(
                root,
                "cifar10",
                batch_size,
                download,
                task_name="cifar10",
                image_size=32,
                channels=3,
            )
        )
    return tasks


CALTECH101_SILHOUETTES_URL = (
    "https://people.cs.umass.edu/~marlin/data/caltech101_silhouettes_28_split1.mat"
)
OMNIGLOT_CHARDATA_URL = (
    "https://raw.githubusercontent.com/yburda/iwae/master/datasets/OMNIGLOT/chardata.mat"
)


def _ensure_mat_file(path: Path, url: str, download: bool) -> None:
    if path.exists():
        return
    if not download:
        raise FileNotFoundError(
            f"Missing legacy COFMI file: {path}. "
            "Pass --download to fetch it automatically, or place the file there manually."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urlretrieve(url, path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download legacy COFMI file from {url} to {path}. "
            "Download it manually and rerun with --no-download."
        ) from exc


def _load_mat_arrays(
    path: str | Path,
    train_key: str,
    test_key: str,
    url: str,
    download: bool,
    transpose: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        import scipy.io as scio
    except ImportError as exc:
        raise ImportError("scipy is required for local .mat benchmarks such as COFMI.") from exc

    path = Path(path)
    _ensure_mat_file(path, url=url, download=download)
    data = scio.loadmat(str(path))
    train = torch.as_tensor(data[train_key]).float()
    test = torch.as_tensor(data[test_key]).float()
    if transpose:
        train = train.t()
        test = test.t()
    return train, test


def mat_task(
    name: str,
    train_x: torch.Tensor,
    test_x: torch.Tensor,
    batch_size: int,
) -> TaskBundle:
    return TaskBundle(
        name,
        make_loader(train_x, batch_size=batch_size, shuffle=True),
        make_loader(test_x, batch_size=batch_size, shuffle=False),
    )


def cofmi_tasks(
    root: str | Path,
    batch_size: int,
    download: bool = False,
    four_task_order: bool = False,
    binarize_mat: bool = True,
) -> list[TaskBundle]:
    """Legacy CUGM COFMI-style setup with local Caltech/Omniglot .mat files."""

    root = Path(root)
    caltech_train, caltech_test = _load_mat_arrays(
        root / "caltech101_silhouettes_28_split1.mat",
        train_key="train_data",
        test_key="test_data",
        url=CALTECH101_SILHOUETTES_URL,
        download=download,
    )
    omniglot_train, omniglot_test = _load_mat_arrays(
        root / "chardata.mat",
        train_key="data",
        test_key="testdata",
        url=OMNIGLOT_CHARDATA_URL,
        download=download,
        transpose=True,
    )
    if binarize_mat:
        caltech_train = (caltech_train >= 0.5).float()
        caltech_test = (caltech_test >= 0.5).float()
        omniglot_train = (omniglot_train >= 0.5).float()
        omniglot_test = (omniglot_test >= 0.5).float()

    mnist = single_dataset_task(root, "mnist", batch_size, download, task_name="mnist")
    fashion = single_dataset_task(root, "fashion", batch_size, download, task_name="fashion")
    inverse_fashion = single_dataset_task(
        root,
        "fashion",
        batch_size,
        download,
        task_name="inverse-fashion",
        invert=True,
    )
    caltech = mat_task("caltech101", caltech_train, caltech_test, batch_size)
    omniglot = mat_task("omniglot", omniglot_train, omniglot_test, batch_size)
    if four_task_order:
        return [mnist, fashion, caltech, omniglot]
    return [caltech, omniglot, fashion, mnist, inverse_fashion]


def build_benchmark(
    benchmark: str,
    root: str | Path,
    batch_size: int,
    download: bool = True,
) -> list[TaskBundle]:
    benchmark = benchmark.lower().replace("_", "-")
    if benchmark == "split-mnist":
        return split_class_tasks(root, "mnist", batch_size, download=download)
    if benchmark in {"split-fashion", "split-fmnist"}:
        return split_class_tasks(root, "fashion", batch_size, download=download)
    if benchmark == "split-cifar10":
        return split_class_tasks(
            root,
            "cifar10",
            batch_size,
            download=download,
            image_size=32,
            channels=3,
        )
    if benchmark == "mnist":
        return [single_dataset_task(root, "mnist", batch_size, download)]
    if benchmark in {"fashion", "fashion-mnist", "fmnist"}:
        return [single_dataset_task(root, "fashion", batch_size, download)]
    if benchmark in {"cifar", "cifar10", "cifar-10"}:
        return [
            single_dataset_task(
                root,
                "cifar10",
                batch_size,
                download,
                task_name="cifar10",
                image_size=32,
                channels=3,
            )
        ]
    if benchmark == "cugm-cross-domain":
        return cugm_cross_domain_tasks(root, batch_size, download=download)
    if benchmark == "cofmi":
        return cofmi_tasks(root, batch_size, download=download)
    if benchmark == "cofmi-4":
        return cofmi_tasks(root, batch_size, download=download, four_task_order=True)
    if benchmark == "msfir":
        return msfir_tasks(root, batch_size, download=download)
    if benchmark == "msfir-legacy":
        return msfir_tasks(root, batch_size, download=download, legacy_inverse_mnist=True)
    if benchmark == "msfir-cifar":
        return msfir_tasks(
            root,
            batch_size,
            download=download,
            include_cifar=True,
            legacy_inverse_mnist=True,
        )
    raise ValueError(
        "Unknown benchmark '{0}'. Choose split-mnist, split-fashion, split-cifar10, "
        "mnist, fashion, cifar10, cugm-cross-domain, cofmi, cofmi-4, msfir, "
        "msfir-legacy, or msfir-cifar.".format(benchmark)
    )

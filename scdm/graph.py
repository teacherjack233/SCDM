from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import torch
from torch import nn

from .config import SpikingModelConfig
from .losses import flatten_images
from .nodes import SpikingBaseNode, SpikingSpecificNode


NodeKind = Literal["base", "specific"]


@dataclass
class SpikingNodeRecord:
    kind: NodeKind
    module_index: int
    task_id: int
    name: str


@dataclass
class SpikingExpansionDecision:
    kind: NodeKind
    scores: torch.Tensor
    weights: torch.Tensor
    threshold: float


class SpikingDynamicExpansionGraph(nn.Module):
    """Dynamic expansion graph using FSVAE-style spiking nodes."""

    def __init__(self, config: SpikingModelConfig) -> None:
        super().__init__()
        self.config = config
        self.base_nodes = nn.ModuleList()
        self.specific_nodes = nn.ModuleList()
        self.records: list[SpikingNodeRecord] = []
        self.register_buffer("adjacency", torch.zeros(0, 0))

    def nodes(self) -> list[SpikingBaseNode | SpikingSpecificNode]:
        out: list[SpikingBaseNode | SpikingSpecificNode] = []
        for record in self.records:
            if record.kind == "base":
                out.append(self.base_nodes[record.module_index])
            else:
                out.append(self.specific_nodes[record.module_index])
        return out

    def _expand_adjacency(self) -> None:
        n_nodes = len(self.records) + 1
        new_adj = torch.zeros(n_nodes, n_nodes, device=self.adjacency.device)
        if self.adjacency.numel():
            new_adj[: self.adjacency.shape[0], : self.adjacency.shape[1]] = self.adjacency
        self.adjacency = new_adj

    def _add_base_node(self, task_id: int) -> SpikingBaseNode:
        node = SpikingBaseNode(self.config, name=f"SB{len(self.base_nodes) + 1}")
        self.base_nodes.append(node)
        self._expand_adjacency()
        self.records.append(SpikingNodeRecord("base", len(self.base_nodes) - 1, task_id, node.name))
        return node

    def _add_specific_node(
        self,
        task_id: int,
        weights: torch.Tensor,
        adaptive: bool,
    ) -> SpikingSpecificNode:
        node = SpikingSpecificNode(
            self.config,
            list(self.base_nodes),
            weights=weights,
            adaptive=adaptive,
            name=f"SS{len(self.specific_nodes) + 1}",
        )
        self.specific_nodes.append(node)
        self._expand_adjacency()
        row = len(self.records)
        for base_index, weight in enumerate(weights.detach().cpu()):
            base_record_index = self._record_index_for_base(base_index)
            self.adjacency[row, base_record_index] = weight
        self.records.append(
            SpikingNodeRecord("specific", len(self.specific_nodes) - 1, task_id, node.name)
        )
        return node

    def _record_index_for_base(self, base_module_index: int) -> int:
        for index, record in enumerate(self.records):
            if record.kind == "base" and record.module_index == base_module_index:
                return index
        raise IndexError(f"Base node {base_module_index} is not in the graph records.")

    @staticmethod
    def edge_weights_from_scores(scores: torch.Tensor) -> torch.Tensor:
        if scores.numel() == 1:
            return torch.ones_like(scores)
        total = scores.sum()
        raw = (total - scores).clamp_min(0.0)
        if raw.sum() <= 1e-12:
            return torch.full_like(scores, 1.0 / scores.numel())
        return raw / raw.sum()

    @torch.no_grad()
    def estimate_bound(
        self,
        node: SpikingBaseNode | SpikingSpecificNode,
        loader: Iterable,
        device: torch.device,
        max_batches: int | None = None,
    ) -> float:
        node.eval()
        values: list[torch.Tensor] = []
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = flatten_images(x).to(device)
            result = node.bound(x)
            values.append(result["bound"].detach().cpu())
        if not values:
            raise ValueError("Cannot estimate a bound from an empty loader.")
        return torch.cat(values).mean().item()

    @torch.no_grad()
    def novelty_scores(
        self,
        probe_loader: Iterable,
        device: torch.device,
        max_batches: int | None,
    ) -> torch.Tensor:
        scores: list[float] = []
        for node in self.base_nodes:
            current = self.estimate_bound(
                node,
                probe_loader,
                device=device,
                max_batches=max_batches,
            )
            reference = node.reference_bound if node.reference_bound is not None else current
            scores.append(abs(reference - current))
        return torch.tensor(scores, dtype=torch.float32)

    def add_task_node(
        self,
        task_id: int,
        probe_loader: Iterable,
        threshold: float,
        device: torch.device,
        adaptive: bool = False,
        max_probe_batches: int | None = 16,
    ) -> tuple[SpikingBaseNode | SpikingSpecificNode, SpikingExpansionDecision]:
        if len(self.base_nodes) == 0:
            node = self._add_base_node(task_id)
            decision = SpikingExpansionDecision("base", torch.empty(0), torch.empty(0), threshold)
            return node.to(device), decision

        scores = self.novelty_scores(
            probe_loader,
            device=device,
            max_batches=max_probe_batches,
        )
        weights = self.edge_weights_from_scores(scores)
        if scores.min().item() > threshold:
            node = self._add_base_node(task_id)
            decision_kind: NodeKind = "base"
        else:
            node = self._add_specific_node(task_id, weights, adaptive=adaptive)
            decision_kind = "specific"
        return node.to(device), SpikingExpansionDecision(decision_kind, scores, weights, threshold)

    def freeze_past_nodes(self, current: SpikingBaseNode | SpikingSpecificNode) -> None:
        for node in self.nodes():
            requires_grad = node is current
            for parameter in node.parameters():
                parameter.requires_grad = requires_grad
        if isinstance(current, SpikingSpecificNode):
            for base in self.base_nodes:
                for parameter in base.parameters():
                    parameter.requires_grad = False
            for parameter in current.parameters():
                parameter.requires_grad = True

    @torch.no_grad()
    def update_reference_bound(
        self,
        node: SpikingBaseNode | SpikingSpecificNode,
        loader: Iterable,
        device: torch.device,
        max_batches: int | None = None,
    ) -> float:
        value = self.estimate_bound(node, loader, device=device, max_batches=max_batches)
        node.reference_bound = value
        return value

    @torch.no_grad()
    def component_scores(self, x: torch.Tensor) -> torch.Tensor:
        if not self.records:
            raise RuntimeError("Cannot score components before training nodes.")
        return torch.stack([node.bound(x)["bound"] for node in self.nodes()], dim=0)

    @torch.no_grad()
    def component_posterior(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.component_scores(x)
        posterior = torch.softmax(scores, dim=0)
        return posterior, scores

    @torch.no_grad()
    def select_component(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        posterior, scores = self.component_posterior(x)
        _, indices = posterior.max(dim=0)
        values = scores.gather(0, indices.unsqueeze(0)).squeeze(0)
        return indices, values

    @torch.no_grad()
    def reconstruct_selected(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        indices, _ = self.select_component(x)
        recon = torch.empty_like(x)
        for node_index, node in enumerate(self.nodes()):
            mask = indices == node_index
            if mask.any():
                recon[mask] = node.reconstruct(x[mask])
        return recon, indices

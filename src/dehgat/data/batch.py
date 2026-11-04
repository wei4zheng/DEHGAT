from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TypedGraphBatch:
    """A disjoint union of typed ego graphs centered on target transactions."""

    x: torch.Tensor
    node_type: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    edge_attr: torch.Tensor
    edge_time_delta: torch.Tensor
    target_index: torch.Tensor
    target_label: torch.Tensor
    target_is_labeled: torch.Tensor
    graph_id: torch.Tensor

    def to(self, device: torch.device | str) -> "TypedGraphBatch":
        return TypedGraphBatch(
            x=self.x.to(device),
            node_type=self.node_type.to(device),
            edge_index=self.edge_index.to(device),
            edge_type=self.edge_type.to(device),
            edge_attr=self.edge_attr.to(device),
            edge_time_delta=self.edge_time_delta.to(device),
            target_index=self.target_index.to(device),
            target_label=self.target_label.to(device),
            target_is_labeled=self.target_is_labeled.to(device),
            graph_id=self.graph_id.to(device),
        )

    @property
    def num_graphs(self) -> int:
        return int(self.target_index.numel())

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

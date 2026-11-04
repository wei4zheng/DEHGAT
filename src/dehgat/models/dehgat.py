from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from dehgat.data.batch import TypedGraphBatch
from .layers import ContinuousTimeEncoder, RelationEdgeTimeAttentionLayer


@dataclass
class DEHGATOutput:
    logits: torch.Tensor
    probabilities: torch.Tensor
    node_embeddings: torch.Tensor
    target_embeddings: torch.Tensor
    subgraph_embeddings: torch.Tensor
    diagnostics: list[dict[str, torch.Tensor]]


class TypeAwareInputEncoder(nn.Module):
    """Use a separate input map for every node type while sharing one hidden space."""

    def __init__(self, input_dims: dict[int, int], hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_dims = dict(input_dims)
        self.projections = nn.ModuleDict(
            {
                str(node_type): nn.Linear(input_dim, hidden_dim)
                for node_type, input_dim in input_dims.items()
            }
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, node_type: torch.Tensor) -> torch.Tensor:
        output = torch.zeros(
            (x.shape[0], next(iter(self.projections.values())).out_features),
            dtype=x.dtype,
            device=x.device,
        )
        for node_type_id, input_dim in self.input_dims.items():
            mask = node_type == node_type_id
            if mask.any():
                values = x[mask, :input_dim]
                output[mask] = F.elu(self.projections[str(node_type_id)](values))
        return self.dropout(output)


class DEHGAT(nn.Module):
    """Dynamic edge-enhanced heterogeneous graph attention with two SSL levels."""

    def __init__(
        self,
        input_dims: dict[int, int],
        num_relations: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        edge_attr_dim: int,
        time_frequencies: int,
        dropout: float,
        negative_slope: float,
        classifier_dropout: float,
    ) -> None:
        super().__init__()
        self.input_encoder = TypeAwareInputEncoder(input_dims, hidden_dim, dropout)
        self.time_encoder = ContinuousTimeEncoder(time_frequencies)
        self.layers = nn.ModuleList(
            [
                RelationEdgeTimeAttentionLayer(
                    hidden_dim=hidden_dim,
                    num_relations=num_relations,
                    num_heads=num_heads,
                    edge_attr_dim=edge_attr_dim,
                    time_dim=self.time_encoder.output_dim,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
                for _ in range(num_layers)
            ]
        )
        self.subgraph_projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(hidden_dim, 1),
        )

    def pool_subgraphs(
        self, node_embeddings: torch.Tensor, graph_id: torch.Tensor, num_graphs: int
    ) -> torch.Tensor:
        pooled = torch.zeros(
            (num_graphs, node_embeddings.shape[1]),
            dtype=node_embeddings.dtype,
            device=node_embeddings.device,
        )
        counts = torch.zeros(num_graphs, dtype=node_embeddings.dtype, device=node_embeddings.device)
        pooled.index_add_(0, graph_id, node_embeddings)
        counts.index_add_(0, graph_id, torch.ones_like(graph_id, dtype=node_embeddings.dtype))
        pooled = pooled / counts.clamp_min(1.0).unsqueeze(-1)
        return F.normalize(self.subgraph_projector(pooled), dim=-1)

    def forward(self, batch: TypedGraphBatch) -> DEHGATOutput:
        h = self.input_encoder(batch.x, batch.node_type)
        time_encoding = self.time_encoder(batch.edge_time_delta)
        diagnostics: list[dict[str, torch.Tensor]] = []
        for layer in self.layers:
            h, layer_diagnostics = layer(
                h=h,
                edge_index=batch.edge_index,
                edge_type=batch.edge_type,
                edge_attr=batch.edge_attr,
                time_encoding=time_encoding,
            )
            diagnostics.append(layer_diagnostics)
        target_embeddings = h[batch.target_index]
        logits = self.classifier(target_embeddings).squeeze(-1)
        probabilities = torch.sigmoid(logits)
        subgraph_embeddings = self.pool_subgraphs(h, batch.graph_id, batch.num_graphs)
        return DEHGATOutput(
            logits=logits,
            probabilities=probabilities,
            node_embeddings=h,
            target_embeddings=target_embeddings,
            subgraph_embeddings=subgraph_embeddings,
            diagnostics=diagnostics,
        )

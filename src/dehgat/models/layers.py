from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def grouped_softmax(scores: torch.Tensor, group_index: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Apply softmax inside destination-node groups for every attention head."""
    if scores.numel() == 0:
        return scores
    expanded_index = group_index[:, None].expand(-1, scores.shape[1])
    maxima = torch.full(
        (num_groups, scores.shape[1]),
        -torch.inf,
        dtype=scores.dtype,
        device=scores.device,
    )
    maxima.scatter_reduce_(0, expanded_index, scores, reduce="amax", include_self=True)
    stable = scores - maxima[group_index]
    numerator = torch.exp(stable)
    denominator = torch.zeros(
        (num_groups, scores.shape[1]),
        dtype=scores.dtype,
        device=scores.device,
    )
    denominator.index_add_(0, group_index, numerator)
    return numerator / denominator[group_index].clamp_min(1e-12)


class ContinuousTimeEncoder(nn.Module):
    """Map nonnegative time gaps to learnable sinusoidal coordinates."""

    def __init__(self, num_frequencies: int) -> None:
        super().__init__()
        if num_frequencies < 1:
            raise ValueError("num_frequencies must be positive")
        base = torch.logspace(-6, 0, steps=num_frequencies)
        self.log_frequency = nn.Parameter(torch.log(base))

    @property
    def output_dim(self) -> int:
        return int(self.log_frequency.numel() * 2)

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        delta_t = delta_t.clamp_min(0.0).unsqueeze(-1)
        frequency = torch.exp(self.log_frequency).unsqueeze(0)
        phase = delta_t * frequency
        return torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)


class RelationEdgeTimeAttentionLayer(nn.Module):
    """Aggregate typed, attributed, and time-aware messages relation by relation."""

    def __init__(
        self,
        hidden_dim: int,
        num_relations: int,
        num_heads: int,
        edge_attr_dim: int,
        time_dim: int,
        dropout: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_relations = num_relations
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = nn.Dropout(dropout)
        self.negative_slope = negative_slope

        self.source_projection = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.target_projection = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.edge_projection = nn.ModuleList(
            [nn.Linear(edge_attr_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.time_projection = nn.ModuleList(
            [nn.Linear(time_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.message_projection = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.edge_message_projection = nn.ModuleList(
            [nn.Linear(edge_attr_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.relation_output = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.attention_vector = nn.Parameter(
            torch.empty(num_relations, num_heads, self.head_dim * 4)
        )
        self.semantic_source = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.semantic_target = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.semantic_query = nn.Parameter(torch.empty(hidden_dim))
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.attention_vector)
        nn.init.normal_(self.semantic_query, std=1.0 / math.sqrt(self.hidden_dim))

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_attr: torch.Tensor,
        time_encoding: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        num_nodes = h.shape[0]
        relation_messages: list[torch.Tensor] = []
        relation_masks: list[torch.Tensor] = []
        attention_values: list[torch.Tensor] = []
        attention_edges: list[torch.Tensor] = []
        attention_relations: list[torch.Tensor] = []

        for relation in range(self.num_relations):
            mask = edge_type == relation
            relation_edge_index = edge_index[:, mask]
            if relation_edge_index.shape[1] == 0:
                relation_messages.append(torch.zeros_like(h))
                relation_masks.append(torch.zeros(num_nodes, dtype=torch.bool, device=h.device))
                continue

            source = relation_edge_index[0]
            target = relation_edge_index[1]
            src_repr = self.source_projection[relation](h[source]).view(
                -1, self.num_heads, self.head_dim
            )
            dst_repr = self.target_projection[relation](h[target]).view(
                -1, self.num_heads, self.head_dim
            )
            edge_repr = self.edge_projection[relation](edge_attr[mask]).view(
                -1, self.num_heads, self.head_dim
            )
            time_repr = self.time_projection[relation](time_encoding[mask]).view(
                -1, self.num_heads, self.head_dim
            )
            attention_input = torch.cat(
                [src_repr, dst_repr, edge_repr, time_repr], dim=-1
            )
            score = torch.einsum(
                "ehd,hd->eh", attention_input, self.attention_vector[relation]
            )
            score = F.leaky_relu(score, negative_slope=self.negative_slope)
            alpha = grouped_softmax(score, target, num_nodes)
            alpha = self.dropout(alpha)

            node_message = self.message_projection[relation](h[source]).view(
                -1, self.num_heads, self.head_dim
            )
            edge_message = self.edge_message_projection[relation](edge_attr[mask]).view(
                -1, self.num_heads, self.head_dim
            )
            message = (node_message + edge_message) * alpha.unsqueeze(-1)
            aggregated = torch.zeros(
                (num_nodes, self.num_heads, self.head_dim),
                dtype=h.dtype,
                device=h.device,
            )
            aggregated.index_add_(0, target, message)
            aggregated = aggregated.reshape(num_nodes, self.hidden_dim)
            aggregated = self.relation_output[relation](aggregated)
            relation_messages.append(aggregated)
            destination_mask = torch.zeros(num_nodes, dtype=torch.bool, device=h.device)
            destination_mask[target] = True
            relation_masks.append(destination_mask)
            attention_values.append(alpha.detach())
            attention_edges.append(relation_edge_index.detach())
            attention_relations.append(
                torch.full(
                    (relation_edge_index.shape[1],),
                    relation,
                    dtype=torch.long,
                    device=h.device,
                )
            )

        stacked = torch.stack(relation_messages, dim=1)
        valid = torch.stack(relation_masks, dim=1)
        semantic_scores = []
        target_context = self.semantic_target(h)
        for relation in range(self.num_relations):
            context = torch.tanh(
                self.semantic_source[relation](stacked[:, relation]) + target_context
            )
            semantic_scores.append(context @ self.semantic_query)
        semantic_score = torch.stack(semantic_scores, dim=1)
        semantic_score = semantic_score.masked_fill(~valid, -torch.inf)
        no_message = ~valid.any(dim=1)
        semantic_score[no_message] = 0.0
        beta = torch.softmax(semantic_score, dim=1)
        beta = beta.masked_fill(~valid, 0.0)
        fused = (stacked * beta.unsqueeze(-1)).sum(dim=1)
        updated = self.layer_norm(h + self.dropout(F.elu(fused)))

        diagnostics = {
            "relation_weights": beta.detach(),
            "edge_attention": torch.cat(attention_values, dim=0)
            if attention_values
            else torch.empty(0, self.num_heads, device=h.device),
            "edge_index": torch.cat(attention_edges, dim=1)
            if attention_edges
            else torch.empty(2, 0, dtype=torch.long, device=h.device),
            "edge_relation": torch.cat(attention_relations, dim=0)
            if attention_relations
            else torch.empty(0, dtype=torch.long, device=h.device),
        }
        return updated, diagnostics

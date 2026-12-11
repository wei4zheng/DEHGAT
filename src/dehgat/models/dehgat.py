"""DEHGAT-v2：动态边增强异构图注意力的 v2 实现（对应论文方法章式 (13)—(29)）。

与同目录下 `DEHGAT-main` 的差别只在「模型内部」，对外接口保持一致：

* 输入投影仍按节点类型分表（式 13）；
* 代理节点不再做 relation-wise 软融合，而是「字段内多头注意力 + 跨字段 softmax」（式 16—22）；
* 读出改为目标条件式（式 28）：``chi = h_center^(L) || mean_{p in P_i} h_p^(1)``，
  经两层 MLP 得投影 ``s``，只在方向对齐损失里使用；
* 输出 ``probabilities`` 是权重校正后的分数 ``sigmoid(logit - log w+)``，与官方口径一致，
  因此 ``metrics`` / ``predict_dataset`` 一行都不用改。

保留 ``num_relations`` / ``dropout`` / ``classifier_dropout`` 这几个旧关键字，
只为让官方 ``scripts`` 与旧配置不必修改即可实例化。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .layers import FixedTimeEncoder, ProxyAttentionLayer


@dataclass
class DEHGATOutput:
    """与官方同名的输出容器；后三个字段是 v2 新增的读出产物。"""

    logits: torch.Tensor
    probabilities: torch.Tensor
    node_embeddings: torch.Tensor
    target_embeddings: torch.Tensor
    subgraph_embeddings: torch.Tensor
    raw_projection: torch.Tensor
    unit_projection: torch.Tensor
    pooled: torch.Tensor
    diagnostics: list[dict[str, torch.Tensor]]


class TypeAwareInputEncoder(nn.Module):
    """式 (13)：每种节点类型一张输入投影表，共享同一隐藏空间。"""

    def __init__(self, input_dims: dict[int, int], hidden_dim: int) -> None:
        super().__init__()
        self.input_dims = dict(input_dims)
        self.projections = nn.ModuleDict(
            {
                str(node_type): nn.Linear(dim, hidden_dim)
                for node_type, dim in input_dims.items()
            }
        )
        for module in self.projections.values():
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, node_type: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(
            (x.shape[0], next(iter(self.projections.values())).out_features),
            dtype=x.dtype,
            device=x.device,
        )
        for node_type_id, width in self.input_dims.items():
            mask = node_type == node_type_id
            if bool(mask.any()):
                out[mask] = F.gelu(self.projections[str(node_type_id)](x[mask, :width]))
        return out


class DEHGAT(nn.Module):
    """v2 编码器：代理注意力 + 门控残差 + 目标条件读出。"""

    def __init__(
        self,
        input_dims: dict[int, int],
        num_fields: int | None = None,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        edge_attr_dim: int = 3,
        time_frequencies: int = 16,
        relation_dim: int = 32,
        subgraph_dim: int = 32,
        subgraph_hidden: int = 128,
        negative_slope: float = 0.2,
        window: float = 1.0,
        center_skip: bool = False,
        num_relations: int | None = None,
        dropout: float = 0.0,
        classifier_dropout: float = 0.0,
        **_legacy,
    ) -> None:
        super().__init__()
        # 官方配置用 num_relations，v2 用 num_fields；两者互为别名。
        fields = num_fields if num_fields is not None else num_relations
        if fields is None:
            raise ValueError("需要 num_fields（或旧名 num_relations）")
        self.d = int(hidden_dim)
        self.num_fields = int(fields)
        self.num_layers = int(num_layers)
        self.time_encoder = FixedTimeEncoder(time_frequencies, window=window)
        self.input_encoder = TypeAwareInputEncoder(input_dims, hidden_dim)
        self.layers = nn.ModuleList(
            [
                ProxyAttentionLayer(
                    hidden_dim=hidden_dim,
                    num_fields=self.num_fields,
                    num_heads=num_heads,
                    edge_attr_dim=edge_attr_dim,
                    time_dim=self.time_encoder.output_dim,
                    score_dim=hidden_dim // num_heads,
                    relation_dim=relation_dim,
                    negative_slope=negative_slope,
                )
                for _ in range(self.num_layers)
            ]
        )
        # 式 (28)：输入是 [中心终态 ‖ 代理一阶状态均值]，宽度 2d
        self.subgraph_projector = nn.Sequential(
            nn.Linear(2 * hidden_dim, subgraph_hidden),
            nn.GELU(),
            nn.Linear(subgraph_hidden, subgraph_dim),
        )
        nn.init.xavier_uniform_(self.subgraph_projector[0].weight)
        nn.init.zeros_(self.subgraph_projector[0].bias)
        nn.init.xavier_uniform_(self.subgraph_projector[2].weight)
        nn.init.zeros_(self.subgraph_projector[2].bias)

        self.classifier = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

        # 可选的中心特征线性旁路（wide & deep），零初始化，默认关闭。
        self.center_skip = bool(center_skip)
        if self.center_skip:
            self.center_linear = nn.Linear(int(input_dims[0]), 1)
            nn.init.zeros_(self.center_linear.weight)
            nn.init.zeros_(self.center_linear.bias)

        # 旧关键字仅做记录：v2 在层内用 LayerNorm + 门控残差，不用 dropout。
        self.legacy_dropout = float(dropout)
        self.legacy_classifier_dropout = float(classifier_dropout)

    def _proxy_context(
        self,
        h_first: torch.Tensor,
        node_type: torch.Tensor,
        graph_id: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        """式 (28) 的 ``h_i^ctx``：图内代理节点一阶状态的均值，空集取 0。"""
        dtype = h_first.dtype
        flag = (node_type == 1).to(dtype).unsqueeze(-1)
        count = torch.zeros(num_graphs, 1, dtype=dtype, device=h_first.device)
        count.index_add_(0, graph_id, flag)
        total = torch.zeros(num_graphs, h_first.shape[1], dtype=dtype, device=h_first.device)
        total.index_add_(0, graph_id, h_first * flag)
        return total / count.clamp_min(1.0)

    def forward(self, batch, positive_weight: float | None = None) -> DEHGATOutput:
        """``positive_weight`` 是训练集负正比 ``w+``；缺省 1.0 时概率即原始 sigmoid。"""
        w_plus = 1.0 if positive_weight is None else float(positive_weight)
        h = self.input_encoder(batch.x, batch.node_type)
        time_encoding = self.time_encoder(batch.edge_time)
        diagnostics: list[dict[str, torch.Tensor]] = []
        h_first: torch.Tensor | None = None
        for index, layer in enumerate(self.layers):
            h, layer_diag = layer(
                h=h,
                node_type=batch.node_type,
                edge_index=batch.edge_index,
                edge_type=batch.edge_type,
                edge_attr=batch.edge_attr,
                time_encoding=time_encoding,
            )
            diagnostics.append(layer_diag)
            if index == 0:
                h_first = h  # h^(1)：式 (28) 读的代理状态
        if h_first is None:
            h_first = h

        center = h[batch.target_index]
        logits = self.classifier(center).squeeze(-1)
        if self.center_skip:
            width = int(self.input_encoder.input_dims[0])
            logits = logits + self.center_linear(batch.x[batch.target_index, :width]).squeeze(-1)

        shift = math.log(max(w_plus, 1e-12))
        calibrated = torch.sigmoid(logits - shift)

        context = self._proxy_context(
            h_first, batch.node_type, batch.graph_id, batch.num_graphs
        )
        raw_projection = self.subgraph_projector(torch.cat([center, context], dim=-1))
        unit_projection = raw_projection / raw_projection.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return DEHGATOutput(
            logits=logits,
            probabilities=calibrated,
            node_embeddings=h,
            target_embeddings=center,
            subgraph_embeddings=unit_projection,
            raw_projection=raw_projection,
            unit_projection=unit_projection,
            pooled=context,
            diagnostics=diagnostics,
        )


__all__ = ["DEHGAT", "DEHGATOutput", "TypeAwareInputEncoder"]

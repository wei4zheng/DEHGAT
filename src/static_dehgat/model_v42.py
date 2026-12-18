"""v4.2 模型：关系/时间感知的代理注意力 + 门控残差 + 目标条件读出。

严格对应 ``DEHGAT_v4_2_method_EN_revised.md`` 的公式编号：

* 式 (13) 类型输入投影 ``h^(0) = GELU(W_φ x + b_φ)``
* 式 (14)(15) 固定频率时间编码与节点内前置 LayerNorm
* 式 (16)—(19) 交易到代理的多头注意力（含边属性与时间项、代理内 softmax）
* 式 (20) 代理到交易的单线性直接消息
* 式 (21) 跨字段注意力 β（仅在有消息的字段上 softmax，空集取 0）
* 式 (22) 门控残差 ``h + 1[deg⁻>0] · γ ⊙ GELU(m)``，γ 初始 0.01
* 式 (23) 原始 logit ℓ 与权重校正分数 q
* 式 (28) 目标条件读出：``χ = h_i^(L) ‖ mean_{p∈P_i} h_p^(1)``，再过两层 MLP 得 s
* 式 (29) 稳定归一化投影（归一化只用于方向对齐）

相对 v4.1 的唯一结构改动在式 (28)：不再对**全图节点**做 mean / grouped 池化，而是固定两条
读到读出的路径——中心终态与其代理的一阶状态。由此 ``h_p^(2)``（第二层的交易→代理更新）
不进入任何读出，其专属参数在式 (34) 下拿不到梯度；这是 v4.2 §3.3.3 明示的性质，
本实现仍按同步方式算完 L 层（与跳过该死分支逐位一致）。
"""
from __future__ import annotations

import math
import os

import torch
from torch import nn
from torch.nn import functional as F


def grouped_softmax(scores: torch.Tensor, group_index: torch.Tensor, num_groups: int) -> torch.Tensor:
    """按目标节点分组的稳定 softmax（与官方实现同一函数形式）。"""
    if scores.numel() == 0:
        return scores
    expanded = group_index[:, None].expand(-1, scores.shape[1])
    maxima = torch.full(
        (num_groups, scores.shape[1]), -torch.inf, dtype=scores.dtype, device=scores.device
    )
    maxima.scatter_reduce_(0, expanded, scores, reduce="amax", include_self=True)
    stable = scores - maxima[group_index]
    numerator = torch.exp(stable)
    denominator = torch.zeros(
        (num_groups, scores.shape[1]), dtype=scores.dtype, device=scores.device
    )
    denominator.index_add_(0, group_index, numerator)
    return numerator / denominator[group_index].clamp_min(1e-12)


TIME_PERIOD_MIN = 60.0  # 1 minute
TIME_PERIOD_MAX = 30 * 86400.0  # 30 days, the history window


def time_frequencies(num_frequencies: int, window: float = 1.0, mode: str | None = None) -> torch.Tensor:
    """Angular frequencies of the fixed time encoding.

    ``log`` (default): periods P_s spaced evenly on a log scale from 1 minute to 30 days,
    omega_s = 2*pi / P_s, so integer-second gaps inside the 30-day window are distinguishable.
    ``legacy``: omega_s = 2^s * pi / window as in the 2026-12-12 runs; with window = 1 s and
    integer-second gaps every phase is a multiple of 2*pi and the encoding is constant.
    The mode can be overridden with the environment variable DEHGAT_TIME_ENCODING.
    Checkpoints store ``omega`` as a buffer, so a loaded model keeps the frequencies it was
    trained with.
    """
    mode = (mode or os.environ.get("DEHGAT_TIME_ENCODING", "log")).lower()
    n = int(num_frequencies)
    if mode == "legacy":
        steps = torch.arange(1, n + 1, dtype=torch.float64)
        return 2.0**steps * math.pi / float(window)
    if mode == "log":
        periods = torch.logspace(
            math.log10(TIME_PERIOD_MIN), math.log10(TIME_PERIOD_MAX), n, dtype=torch.float64
        )
        return 2.0 * math.pi / periods
    raise ValueError(f"unknown time encoding mode: {mode}")


class FixedTimeEncoder(nn.Module):
    """式 (11)：固定频率 ψ(Δt)，频率不学习，float64 计算相位后转模型精度。"""

    def __init__(self, num_frequencies: int, window: float = 1.0, mode: str | None = None) -> None:
        super().__init__()
        self.num_frequencies = int(num_frequencies)
        self.window = float(window)
        omega = time_frequencies(self.num_frequencies, self.window, mode)
        self.register_buffer("omega", omega.float())

    @property
    def output_dim(self) -> int:
        return 2 * self.num_frequencies

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        # 规范要求相位用 float64 计算；MPS 后端不支持 float64，故在此后端退回 float32。
        # 静态数据上 Δt ≡ 0，两种精度给出同一结果。
        if delta_t.device.type == "mps":
            delta = delta_t.clamp_min(0.0).unsqueeze(-1)
            omega = self.omega
        else:
            delta = delta_t.to(torch.float64).clamp_min(0.0).unsqueeze(-1)
            omega = self.omega.to(torch.float64)
        phase = delta * omega.unsqueeze(0)
        out = torch.stack([torch.cos(phase), torch.sin(phase)], dim=-1).reshape(
            delta_t.shape[0], -1
        )
        return out.to(delta_t.dtype)


class V42Layer(nn.Module):
    """一层代理注意力 + 反向直接消息 + 跨字段聚合 + 门控残差。"""

    def __init__(
        self,
        hidden_dim: int,
        num_fields: int,
        num_heads: int,
        edge_attr_dim: int,
        time_dim: int,
        score_dim: int,
        relation_dim: int,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim 必须能被 num_heads 整除")
        self.d = hidden_dim
        self.F = num_fields
        self.K = num_heads
        self.dh = hidden_dim // num_heads
        self.de = score_dim
        self.dt = score_dim
        self.da = relation_dim
        self.slope = negative_slope
        concat_dim = 2 * self.dh + self.de + self.dt

        # 式 (17)：W_tr 跨字段共享，W_{p,f}、P_f、a_f 按字段独立，T 共享
        self.W_tr = nn.Parameter(torch.empty(self.K, self.dh, hidden_dim))
        self.W_p = nn.Parameter(torch.empty(self.F, self.K, self.dh, hidden_dim))
        self.P = nn.Parameter(torch.empty(self.F, self.K, self.de, edge_attr_dim))
        self.T = nn.Parameter(torch.empty(self.K, self.dt, time_dim))
        self.a = nn.Parameter(torch.empty(self.F, self.K, concat_dim))

        # 式 (19)：消息与多头输出
        self.M_fwd = nn.Parameter(torch.empty(self.F, self.K, self.dh, hidden_dim))
        self.B_fwd = nn.Parameter(torch.empty(self.F, self.K, self.dh, edge_attr_dim))
        self.W_O = nn.Parameter(torch.empty(self.F, self.d, self.d))

        # 式 (20)：代理到交易
        self.M_rev = nn.Parameter(torch.empty(self.F, self.d, self.d))
        self.B_rev = nn.Parameter(torch.empty(self.F, self.d, edge_attr_dim))

        # 式 (21)：跨字段
        self.U = nn.Parameter(torch.empty(self.F, self.da, self.d))
        self.V = nn.Parameter(torch.empty(self.da, self.d))
        self.q_rel = nn.Parameter(torch.empty(self.da))

        self.norm = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.gamma = nn.Parameter(torch.full((hidden_dim,), 0.01))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for tensor in (self.W_tr, self.W_p, self.P, self.T, self.M_fwd, self.B_fwd,
                       self.W_O, self.M_rev, self.B_rev, self.U, self.V):
            nn.init.xavier_uniform_(tensor)
        bound = 1.0 / math.sqrt(self.a.shape[-1])
        nn.init.uniform_(self.a, -bound, bound)
        bound_q = 1.0 / math.sqrt(self.da)
        nn.init.uniform_(self.q_rel, -bound_q, bound_q)
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)
        nn.init.constant_(self.gamma, 0.01)

    def forward(
        self,
        h: torch.Tensor,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_attr: torch.Tensor,
        time_encoding: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        num_nodes = h.shape[0]
        ht = self.norm(h)
        source_all = edge_index[0]
        target_all = edge_index[1]

        in_degree = torch.zeros(num_nodes, dtype=h.dtype, device=h.device)
        in_degree.index_add_(
            0, target_all, torch.ones_like(target_all, dtype=h.dtype)
        )

        # ---- 式 (16)—(19)：交易 → 代理 ----
        proxy_message = torch.zeros(num_nodes, self.d, dtype=h.dtype, device=h.device)
        alpha_log: list[torch.Tensor] = []
        for field in range(self.F):
            mask = edge_type == field * 2
            if not bool(mask.any()):
                continue
            src, dst = source_all[mask], target_all[mask]
            z = edge_attr[mask]
            psi = time_encoding[mask]

            w_src = torch.einsum("ed,kod->eko", ht[src], self.W_tr)
            w_dst = torch.einsum("ed,kod->eko", ht[dst], self.W_p[field])
            pz = torch.einsum("eb,kob->eko", z, self.P[field])
            tpsi = torch.einsum("et,kot->eko", psi, self.T)
            cat = torch.cat([w_src, w_dst, pz, tpsi], dim=-1)
            score = torch.einsum("ekc,kc->ek", cat, self.a[field])
            score = F.leaky_relu(score, negative_slope=self.slope)
            alpha = grouped_softmax(score, dst, num_nodes)
            alpha_log.append(alpha.detach())

            node_msg = torch.einsum("ed,kod->eko", ht[src], self.M_fwd[field])
            edge_msg = torch.einsum("eb,kob->eko", z, self.B_fwd[field])
            msg = (node_msg + edge_msg) * alpha.unsqueeze(-1)
            agg = torch.zeros(
                (num_nodes, self.K, self.dh), dtype=h.dtype, device=h.device
            )
            agg.index_add_(0, dst, msg)
            agg = agg.reshape(num_nodes, self.d)
            proxy_message = proxy_message + torch.einsum(
                "nd,od->no", agg, self.W_O[field]
            )

        # ---- 式 (20)：代理 → 交易（每交易每字段至多一个代理） ----
        reverse = torch.zeros(
            (num_nodes, self.F, self.d), dtype=h.dtype, device=h.device
        )
        has_reverse = torch.zeros(
            (num_nodes, self.F), dtype=torch.bool, device=h.device
        )
        for field in range(self.F):
            mask = edge_type == field * 2 + 1
            if not bool(mask.any()):
                continue
            src, dst = source_all[mask], target_all[mask]
            z = edge_attr[mask]
            msg = torch.einsum("ed,od->eo", ht[src], self.M_rev[field]) + torch.einsum(
                "eb,ob->eo", z, self.B_rev[field]
            )
            buffer = torch.zeros(num_nodes, self.d, dtype=h.dtype, device=h.device)
            buffer.index_add_(0, dst, msg)
            reverse[:, field, :] = buffer
            has_reverse[:, field] = True

        # ---- 式 (21)：跨字段 softmax，空集取 0 ----
        context = torch.tanh(
            torch.einsum("nfd,fad->nfa", reverse, self.U)
            + torch.einsum("nd,ad->na", ht, self.V).unsqueeze(1)
        )
        relation_score = torch.einsum("nfa,a->nf", context, self.q_rel)
        relation_score = relation_score.masked_fill(~has_reverse, -torch.inf)
        empty = ~has_reverse.any(dim=1)
        relation_score = relation_score.masked_fill(empty[:, None], 0.0)
        beta = torch.softmax(relation_score, dim=1)
        beta = beta.masked_fill(~has_reverse, 0.0)
        transaction_message = (beta.unsqueeze(-1) * reverse).sum(dim=1)

        # ---- 式 (22)：门控残差 ----
        is_proxy = (node_type == 1).unsqueeze(-1)
        message = torch.where(is_proxy, proxy_message, transaction_message)
        gate = (in_degree > 0).to(h.dtype).unsqueeze(-1)
        updated = h + gate * self.gamma * F.gelu(message)

        diagnostics = {
            "alpha_mean": torch.cat(alpha_log).mean() if alpha_log else h.new_zeros(()),
            "beta_mean": beta.mean(),
            "nodes": torch.tensor(float(num_nodes), device=h.device),
        }
        return updated, diagnostics


class V42Encoder(nn.Module):
    """式 (13) 的类型输入投影。"""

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
        for node_type_id in self.input_dims:
            mask = node_type == node_type_id
            if bool(mask.any()):
                width = self.input_dims[node_type_id]
                out[mask] = F.gelu(self.projections[str(node_type_id)](x[mask, :width]))
        return out


class DEHGATV42(nn.Module):
    def __init__(
        self,
        input_dims: dict[int, int],
        num_fields: int,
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
    ) -> None:
        super().__init__()
        self.d = hidden_dim
        self.num_fields = num_fields
        self.num_layers = int(num_layers)
        self.time_encoder = FixedTimeEncoder(time_frequencies, window=window)
        self.encoder = V42Encoder(input_dims, hidden_dim)
        self.layers = nn.ModuleList(
            [
                V42Layer(
                    hidden_dim=hidden_dim,
                    num_fields=num_fields,
                    num_heads=num_heads,
                    edge_attr_dim=edge_attr_dim,
                    time_dim=self.time_encoder.output_dim,
                    score_dim=hidden_dim // num_heads,
                    relation_dim=relation_dim,
                    negative_slope=negative_slope,
                )
                for _ in range(num_layers)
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

        # 可选的中心特征线性旁路（wide & deep）：logit = classifier(h_center) + wᵀ x_center。
        # 动机：IEEE-CIS 的中心节点是 431 维稀疏标准特征，经 Linear(431→64) 压缩后
        # 与 GBDT 的容量差距明显（随机划分 GBDT AUPRC 0.675 vs 本节 0.49）。
        # 零初始化 ⇒ 打开开关时初始输出与 v2 完全一致，只学「图分支解释不了的残差」。
        self.center_skip = bool(center_skip)
        if self.center_skip:
            center_dim = int(input_dims[0])
            self.center_linear = nn.Linear(center_dim, 1)
            nn.init.zeros_(self.center_linear.weight)
            nn.init.zeros_(self.center_linear.bias)

    def _proxy_context(
        self,
        h_first: torch.Tensor,
        node_type: torch.Tensor,
        graph_id: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        """式 (28) 的 ``h_i^ctx``：图内代理节点**一阶**状态的均值，空集取 0。

        只有中心自己的代理进入图（§3.2.1），所以这里等价于 ``mean_{p∈P_i} h_p^(1)``；
        分母用 clamp_min(1) 保证无代理的查询图得到零向量而不是 NaN。
        """
        dtype = h_first.dtype
        flag = (node_type == 1).to(dtype).unsqueeze(-1)
        count = torch.zeros(num_graphs, 1, dtype=dtype, device=h_first.device)
        count.index_add_(0, graph_id, flag)
        total = torch.zeros(num_graphs, h_first.shape[1], dtype=dtype, device=h_first.device)
        total.index_add_(0, graph_id, h_first * flag)
        return total / count.clamp_min(1.0)

    def forward(self, batch, positive_weight: float) -> dict[str, torch.Tensor]:
        h = self.encoder(batch.x, batch.node_type)
        time_encoding = self.time_encoder(batch.edge_time)
        diag: list[dict[str, torch.Tensor]] = []
        h_first = None
        for index, layer in enumerate(self.layers):
            h, layer_diag = layer(
                h=h,
                node_type=batch.node_type,
                edge_index=batch.edge_index,
                edge_type=batch.edge_type,
                edge_attr=batch.edge_attr,
                time_encoding=time_encoding,
            )
            diag.append(layer_diag)
            if index == 0:
                h_first = h  # h^(1)：式 (28) 读的代理状态
        if h_first is None:  # num_layers == 0 的退化情形，按规范不出现
            h_first = h

        center = h[batch.target_index]
        logits = self.classifier(center).squeeze(-1)
        if self.center_skip:
            width = int(self.encoder.input_dims[0])
            logits = logits + self.center_linear(
                batch.x[batch.target_index, :width]
            ).squeeze(-1)
        shift = math.log(max(positive_weight, 1e-12))
        calibrated = torch.sigmoid(logits - shift)
        context = self._proxy_context(
            h_first, batch.node_type, batch.graph_id, batch.num_graphs
        )
        raw_projection = self.subgraph_projector(torch.cat([center, context], dim=-1))
        unit_projection = raw_projection / raw_projection.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return {
            "logits": logits,
            "calibrated": calibrated,
            "node_embeddings": h,
            "raw_projection": raw_projection,
            "unit_projection": unit_projection,
            "pooled": context,
            "layer_diagnostics": diag,
        }

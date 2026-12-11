"""v2 注意力层：代理内软注意力 + 反向直接消息 + 跨字段聚合 + 门控残差。

公式对照（``docs/MODEL_SPECIFICATION.md`` 与论文方法章）：

* 式 (14) 固定频率时间编码 ``psi(dt) = [cos(omega_k dt), sin(omega_k dt)]``，频率不学习；
* 式 (16)—(19) 交易→代理的多头注意力，边属性项与时间项进打分，代理内做 softmax；
* 式 (20) 代理→交易的单线性直接消息（每交易每字段至多一个代理）；
* 式 (21) 跨字段注意力 ``beta``，只在有消息的字段上归一化，空集取 0；
* 式 (22) 门控残差 ``h + 1[deg>0] * gamma * GELU(m)``，``gamma`` 初始 0.01。

与官方 ``RelationEdgeTimeAttentionLayer`` 的差别：官方按「关系」建参数并先做 relation-wise
聚合再软融合；v2 按「字段」建参数，正反向用两套独立投影，并在节点内先做 LayerNorm。
"""
from __future__ import annotations

import math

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


class FixedTimeEncoder(nn.Module):
    """式 (14)：固定频率 ``psi(dt)``，相位用 float64 计算（MPS 无 float64，退回 float32）。"""

    def __init__(self, num_frequencies: int, window: float = 1.0) -> None:
        super().__init__()
        self.num_frequencies = int(num_frequencies)
        self.window = float(window)
        steps = torch.arange(1, self.num_frequencies + 1, dtype=torch.float64)
        omega = 2.0**steps * math.pi / self.window
        self.register_buffer("omega", omega.float())

    @property
    def output_dim(self) -> int:
        return 2 * self.num_frequencies

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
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


class ProxyAttentionLayer(nn.Module):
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

        # 式 (20)：代理→交易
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
        in_degree.index_add_(0, target_all, torch.ones_like(target_all, dtype=h.dtype))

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
        reverse = torch.zeros((num_nodes, self.F, self.d), dtype=h.dtype, device=h.device)
        has_reverse = torch.zeros((num_nodes, self.F), dtype=torch.bool, device=h.device)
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


# 兼容旧名：官方脚本与文档里按这两个类名引用
RelationEdgeTimeAttentionLayer = ProxyAttentionLayer
ContinuousTimeEncoder = FixedTimeEncoder

__all__ = [
    "grouped_softmax",
    "FixedTimeEncoder",
    "ContinuousTimeEncoder",
    "ProxyAttentionLayer",
    "RelationEdgeTimeAttentionLayer",
]

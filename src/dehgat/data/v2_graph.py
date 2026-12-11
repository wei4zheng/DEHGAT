"""v2 候选图构造：静态关系图（YelpChi / Amazon）与时序交易流（IEEE-CIS / 合成流）。

与官方仓库的差别只在「图怎么建」，不在「怎么训练」：

* 代理节点特征固定五维 ``[log(1+c_sel), log(1+c_omit), a_bar, log(1+dt/dt0), delta]``；
* 查询边双向成对，关系数 ``2F``（``field*2`` 交易→代理，``field*2+1`` 代理→交易）；
* 弱/强视图共用同一历史预算 ``b``，只在历史边对丢弃与输入遮蔽上不同；
* 静态数据没有时间与金额，``a_bar``、``dt`` 两维固定为 0，但 ``c_sel / c_omit`` 的拆分保留。

两个构造器输出同一个 :class:`V2Batch`，所以 ``models/dehgat.py`` 与 ``training/trainer.py``
对静态、时序数据完全共用。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch




@dataclass
class V2Batch:
    """一批互不相交的 v4.1 候选图（中心 + 自有代理 + 选中历史）。"""

    x: torch.Tensor
    node_type: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    edge_attr: torch.Tensor
    edge_time: torch.Tensor
    target_index: torch.Tensor
    target_label: torch.Tensor
    target_is_labeled: torch.Tensor
    graph_id: torch.Tensor
    proxy_index: torch.Tensor
    num_fields: int

    def to(self, device: torch.device | str) -> "V2Batch":
        kw = {
            name: getattr(self, name).to(device)
            for name in (
                "x",
                "node_type",
                "edge_index",
                "edge_type",
                "edge_attr",
                "edge_time",
                "target_index",
                "target_label",
                "target_is_labeled",
                "graph_id",
                "proxy_index",
            )
        }
        return V2Batch(num_fields=self.num_fields, **kw)

    @property
    def num_graphs(self) -> int:
        return int(self.target_index.numel())

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


class V2StaticGraphBuilder:
    """在静态关系图上前向构造 v4.1 的局部候选图与两种视图。"""

    def __init__(
        self,
        dataset,
        feature_dim: int,
        num_fields: int = 3,
        b: int = 50,
        standardize: bool = True,
        feature_clip: float | None = None,
    ) -> None:
        self.dataset = dataset
        self.labels = np.asarray(dataset.data.labels, dtype=np.int64)
        self.labeled_mask = np.asarray(dataset.data.labeled_mask, dtype=bool)
        self.relations: list[sp.csr_matrix] = dataset.data.relations
        self.num_fields = int(num_fields)
        if len(self.relations) != self.num_fields:
            raise ValueError(
                f"字段组数 {self.num_fields} 与关系数 {len(self.relations)} 不一致"
            )
        self.b = int(b)

        raw = np.asarray(dataset.data.features, dtype=np.float64)
        train_indices = dataset.indices("train")
        finite = np.isfinite(raw)
        if standardize:
            observed = finite.copy()
            observed[np.setdiff1d(np.arange(len(raw)), train_indices)] = False
            counts = observed.sum(axis=0)
            sums = np.where(observed, raw, 0.0).sum(axis=0)
            mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
            centred = np.where(observed, raw - mean, 0.0)
            var = np.divide((centred ** 2).sum(axis=0), counts, out=np.ones_like(sums), where=counts > 0)
            std = np.sqrt(var)
            scale = np.where(std >= 1e-6, std, 1.0)
            values = np.where(finite, (raw - mean) / scale, 0.0)
            missing = (~finite).astype(np.float32)
            self.x_transaction = np.concatenate([values, missing], axis=1).astype(np.float32)
            self.feature_dim = int(self.x_transaction.shape[1])
        else:
            values = np.where(finite, raw, 0.0)
            self.x_transaction = values.astype(np.float32)
            self.feature_dim = int(self.x_transaction.shape[1])

        # 冻结边属性用的完整度数（与采样无关）
        self.degree = [
            np.asarray(relation.sum(axis=1)).reshape(-1).astype(np.float64)
            for relation in self.relations
        ]
        self.input_dims = {0: self.feature_dim, 1: 5}
        self.max_input_dim = max(self.input_dims.values())

        # 输入 winsorisation：仅截断交易节点，代理节点的五维计数不动（默认关闭）。
        self.feature_clip = None if feature_clip is None else float(feature_clip)

    def _transaction_row(self, node: int) -> np.ndarray:
        """交易节点的一行输入（copy + 可选截断）。行索引是视图，必须 copy。"""
        row = self.x_transaction[node].copy()
        if self.feature_clip is not None:
            np.clip(row, -self.feature_clip, self.feature_clip, out=row)
        return row

    # ---------- 单查询构件 ----------

    def _frozen_z(self, node: int, field: int) -> np.ndarray:
        """z_{j f} = [log(1+c), log(1+Δ/Δ0), δ]，静态适配后时间与金额分量固定为 0。"""
        c = self.degree[field][node]
        return np.array([np.log1p(c), 0.0, 0.0], dtype=np.float32)

    def _proxy_feature(self, node: int, field: int, selected: int) -> np.ndarray:
        """式 (5)(6)：x_p = [log(1+c^sel), log(1+c^omit), ā, log(1+Δ/Δ0), δ]。

        静态数据只有 c^sel / c^omit 两维非零；``ā``、``Δ`` 无定义固定为 0，δ 无缺失信号。
        ``c^sel + c^omit = deg``，与 v4.2 §3.1.3 的「选中 / 省略关联」分解一致。
        """
        total = float(self.degree[field][node])
        c_sel = float(min(total, float(selected)))
        c_omit = float(max(total - c_sel, 0.0))
        return np.array(
            [np.log1p(c_sel), np.log1p(c_omit), 0.0, 0.0, 0.0], dtype=np.float32
        )

    def _sample_history(self, node: int, field: int) -> np.ndarray:
        """``H_if``：静态图无时间戳，用**查询固定**的确定性置换取前 b 个。

        种子只由 (center, field) 决定，因此 (i) 同一查询在任何 epoch、任何视图下得到同一个
        ``H_if``（v4.2 §3.2.2 要求两视图从同一候选历史出发）；(ii) 选择与标签、迭代顺序无关，
        不会退化成「取 ID 最大的 b 个」这种与数据排列相关的规则。
        """
        relation = self.relations[field]
        start, stop = relation.indptr[node], relation.indptr[node + 1]
        neighbors = np.asarray(relation.indices[start:stop], dtype=np.int64)
        if neighbors.size == 0 or self.b <= 0:
            return np.empty(0, dtype=np.int64)
        neighbors = neighbors[neighbors != node]
        if neighbors.size <= self.b:
            return np.sort(neighbors)
        rng = np.random.default_rng([int(node), int(field)])
        return np.sort(rng.choice(neighbors, size=self.b, replace=False)).astype(np.int64)

    # ---------- 批构造 ----------

    def sample_batch(
        self,
        targets: np.ndarray,
        edge_drop: float = 0.0,
        feature_mask: float = 0.0,
        seed: int | None = None,
    ) -> V2Batch:
        """构造一批查询图。两视图共用同一 b：预算不随视图变化（v4.2 §3.2.2）。"""
        rng = np.random.default_rng(seed)
        targets = np.asarray(targets, dtype=np.int64)

        x_rows: list[np.ndarray] = []
        node_types: list[int] = []
        graph_ids: list[int] = []
        proxy_global: list[int] = []
        edge_src: list[int] = []
        edge_dst: list[int] = []
        edge_type: list[int] = []
        edge_attr: list[np.ndarray] = []
        edge_time: list[float] = []
        target_local: list[int] = []
        labels: list[int] = []
        labeled_flags: list[bool] = []

        for graph_id, center in enumerate(targets.tolist()):
            base = len(node_types)
            center_local = base
            target_local.append(center_local)
            # 必须 copy：2D 数组的行索引是视图，遮蔽增广会原地改写训练特征矩阵
            x_rows.append(self._transaction_row(center))
            node_types.append(0)
            graph_ids.append(graph_id)

            # 中心交易始终保留完整输入（v4.1 §3.2.2）
            pending: list[tuple[int, int, int, int]] = []  # (local_j, field, global_j, proxy_local)
            center_proxy: dict[int, int] = {}

            for field in range(self.num_fields):
                if self.degree[field][center] <= 0:
                    continue  # 全组缺失：不建代理、不建边
                # 先定 H_if，代理特征才知道 c^sel / c^omit 各是多少（式 5 的覆盖分解）
                history = self._sample_history(center, field)
                proxy_local = len(node_types)
                row = np.zeros(self.max_input_dim, dtype=np.float32)
                row[:5] = self._proxy_feature(center, field, int(history.size))
                x_rows.append(row)
                node_types.append(1)
                graph_ids.append(graph_id)
                proxy_global.append(proxy_local)
                center_proxy[field] = proxy_local

                # 查询边对
                za = self._frozen_z(center, field)
                edge_src.append(center_local)
                edge_dst.append(proxy_local)
                edge_type.append(field * 2)
                edge_attr.append(za)
                edge_time.append(0.0)
                edge_src.append(proxy_local)
                edge_dst.append(center_local)
                edge_type.append(field * 2 + 1)
                edge_attr.append(za)
                edge_time.append(0.0)

                for node in history.tolist():
                    pending.append((node, field, center, proxy_local))

            # 历史节点去重：同一交易被多个字段选中时保留多组边、复用一个节点
            local_of: dict[int, int] = {}
            for node, field, _, proxy_local in pending:
                if node not in local_of:
                    local_of[node] = len(node_types)
                    x_rows.append(self._transaction_row(node))
                    node_types.append(0)
                    graph_ids.append(graph_id)
                local_j = local_of[node]
                if edge_drop > 0 and rng.random() < edge_drop:
                    continue
                zj = self._frozen_z(node, field)
                edge_src.append(local_j)
                edge_dst.append(proxy_local)
                edge_type.append(field * 2)
                edge_attr.append(zj)
                edge_time.append(0.0)
                edge_src.append(proxy_local)
                edge_dst.append(local_j)
                edge_type.append(field * 2 + 1)
                edge_attr.append(zj)
                edge_time.append(0.0)

            # 仅遮蔽非目标节点（历史交易），中心与代理保持不变
            if feature_mask > 0:
                for local_j in local_of.values():
                    width = self.input_dims[0]
                    mask = rng.random(width) < feature_mask
                    if mask.any():
                        x_rows[local_j][mask] = 0.0

            labels.append(int(self.labels[center]))
            labeled_flags.append(bool(self.labeled_mask[center]))

        x = torch.from_numpy(np.stack(x_rows)).float()
        batch = V2Batch(
            x=x,
            node_type=torch.tensor(node_types, dtype=torch.long),
            edge_index=torch.tensor(
                [edge_src, edge_dst], dtype=torch.long
            ).reshape(2, -1),
            edge_type=torch.tensor(edge_type, dtype=torch.long),
            edge_attr=torch.from_numpy(
                np.stack(edge_attr) if edge_attr else np.zeros((0, 3), dtype=np.float32)
            ).float(),
            edge_time=torch.zeros(len(edge_time), dtype=torch.float32),
            target_index=torch.tensor(target_local, dtype=torch.long),
            target_label=torch.tensor(labels, dtype=torch.float32),
            target_is_labeled=torch.tensor(labeled_flags, dtype=torch.bool),
            graph_id=torch.tensor(graph_ids, dtype=torch.long),
            proxy_index=torch.tensor(proxy_global, dtype=torch.long),
            num_fields=self.num_fields,
        )
        return batch




# 时间参考量：Δ0 = 1 秒（spec §3.1.3）
DELTA0 = 1.0


def _first_attr(obj, names: tuple[str, ...], default=None):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


class V2TemporalGraphBuilder:
    """在时序交易流上按 v4.1 §3.1–3.2 前向构造候选图与两种视图。"""

    def __init__(
        self,
        dataset,
        num_fields: int | None = None,
        b: int = 50,
        window: float | None = None,
        standardize: bool = False,
        add_missing_indicator: bool = True,
        cache_dir: str | Path | None = None,
        feature_clip: float | None = None,
    ) -> None:
        self.dataset = dataset
        data = dataset.data

        self.labels = np.asarray(data.labels).reshape(-1).astype(np.int64)
        self.labeled_mask = np.asarray(data.labeled_mask, dtype=bool)
        self.times = np.asarray(data.times, dtype=np.float64).reshape(-1)

        features = _first_attr(data, ("transaction_features", "transaction_x"))
        if features is None:
            raise AttributeError(
                "数据集缺少 transaction_features / transaction_x，无法构造 v4.1 候选图"
            )
        # 时序数据可达数十万行 × 数百维，全程 float32，避免 float64 拷贝撑爆内存
        raw = np.asarray(features, dtype=np.float32)

        proxy_ids = np.asarray(data.proxy_ids)
        if proxy_ids.ndim == 1:
            proxy_ids = proxy_ids[:, None]
        self.proxy_ids = proxy_ids.astype(np.int64)
        self.num_fields = int(num_fields or self.proxy_ids.shape[1])
        if self.proxy_ids.shape[1] != self.num_fields:
            raise ValueError(
                f"num_fields={self.num_fields} 与 proxy_ids 列数 {self.proxy_ids.shape[1]} 不一致"
            )

        missing = getattr(data, "proxy_missing", None)
        if missing is None:
            self.missing = np.zeros(self.proxy_ids.shape, dtype=bool)
        else:
            self.missing = np.asarray(missing, dtype=bool).reshape(self.proxy_ids.shape)

        amount = getattr(data, "amount_log", None)
        if amount is None:
            self.amount = np.zeros(len(self.labels), dtype=np.float64)
        else:
            self.amount = np.asarray(amount, dtype=np.float64).reshape(-1)

        self.b = int(b)
        self.window = float(
            window if window is not None else getattr(dataset, "history_window", 30 * 86400.0)
        )

        # ---- 交易输入：训练段拟合变换，缺失指示按需拼接（spec 附录 A.2）----
        finite = np.isfinite(raw)
        all_finite = bool(finite.all())
        values = raw if all_finite else np.where(finite, raw, 0.0)
        if standardize:
            train_indices = np.asarray(dataset.indices("train"), dtype=np.int64)
            observed = finite.copy()
            observed[np.setdiff1d(np.arange(len(raw)), train_indices)] = False
            counts = observed.sum(axis=0)
            sums = np.where(observed, values, 0.0).sum(axis=0, dtype=np.float64)
            mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
            centred = np.where(observed, values - mean.astype(np.float32), 0.0)
            var = np.divide(
                (centred**2).sum(axis=0, dtype=np.float64),
                counts,
                out=np.ones_like(sums),
                where=counts > 0,
            )
            std = np.sqrt(var)
            scale = np.where(std >= 1e-6, std, 1.0).astype(np.float32)
            values = np.where(
                finite, (values - mean.astype(np.float32)) / scale, 0.0
            ).astype(np.float32)

        blocks = [np.asarray(values, dtype=np.float32)]
        if add_missing_indicator and not all_finite:
            blocks.append((~finite).astype(np.float32))
        self.x_transaction = (
            blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
        )
        self.feature_dim = int(self.x_transaction.shape[1])

        # 输入 winsorisation：标准化后的交易特征按 ±feature_clip 截断（None = 关闭）。
        # 动机见 IEEE 归因：test 期一批交易的 V 列跑到 ~10σ，MLP 头线性外推把分数推到 1，
        # 而树模型在叶节点处自然饱和。截断只作用于交易节点，不碰代理节点的 5 维计数。
        self.feature_clip = None if feature_clip is None else float(feature_clip)

        self.input_dims = {0: self.feature_dim, 1: 5}
        self.max_input_dim = max(self.input_dims.values())

        # ---- 逐字段分组索引：组内按 (time, id) 升序（spec §3.2.1 的稳定顺序）----
        self._order: list[np.ndarray] = []
        self._keys: list[np.ndarray] = []
        self._starts: list[np.ndarray] = []
        for field in range(self.num_fields):
            order = np.argsort(self.proxy_ids[:, field], kind="stable")
            keys = self.proxy_ids[order, field]
            uniq, starts = np.unique(keys, return_index=True)
            self._order.append(order)
            self._keys.append(uniq)
            self._starts.append(np.append(starts, len(keys)).astype(np.int64))

        # ---- 冻结属性与窗口统计（预计算一次，训练时只查表）----
        self.count, self.agent_stats, self.frozen_z = self._precompute(cache_dir)

    def _transaction_row(self, node: int) -> np.ndarray:
        """交易节点的一行输入（copy + 可选截断）。行索引是视图，必须 copy。"""
        row = self.x_transaction[node].copy()
        if self.feature_clip is not None:
            np.clip(row, -self.feature_clip, self.feature_clip, out=row)
        return row

    # ------------------------------------------------------------------ 预计算

    def _cache_path(self, cache_dir: str | Path | None) -> Path | None:
        if cache_dir is None:
            return None
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(
            f"{len(self.labels)}|{self.num_fields}|{self.b}|{self.window:.3f}|"
            f"{float(self.times.min()):.3f}|{float(self.times.max()):.3f}".encode()
        ).hexdigest()[:12]
        return cache_dir / f"v42_stats_{key}.npz"

    def _precompute(self, cache_dir: str | Path | None):
        path = self._cache_path(cache_dir)
        if path is not None and path.exists():
            blob = np.load(path)
            return blob["count"], blob["agent_stats"], blob["frozen_z"]

        n = len(self.labels)
        count = np.zeros((n, self.num_fields), dtype=np.int32)
        agent_stats = np.zeros((n, self.num_fields, 4), dtype=np.float32)
        frozen_z = np.zeros((n, self.num_fields, 3), dtype=np.float32)

        for field in range(self.num_fields):
            order = self._order[field]
            starts = self._starts[field]
            for group in range(len(starts) - 1):
                members = order[starts[group] : starts[group + 1]]
                if members.size == 0:
                    continue
                t_member = self.times[members]
                amount = self.amount[members]
                cumsum = np.concatenate([[0.0], np.cumsum(amount)])

                # 窗口 (t - T_w, t)：左端严格、右端严格（同时间戳互不可见，式 7）
                lo = np.searchsorted(t_member, t_member - self.window, side="right")
                hi = np.searchsorted(t_member, t_member, side="left")
                cnt = np.maximum(hi - lo, 0)
                gap = np.where(
                    cnt > 0, t_member - t_member[np.maximum(hi - 1, 0)], self.window
                )
                gap = np.where(cnt > 0, gap, self.window)
                mean_amount = np.where(
                    cnt > 0,
                    (cumsum[hi] - cumsum[lo]) / np.maximum(cnt, 1),
                    0.0,
                )
                absent = self.missing[members, field].astype(np.float32)

                count[members, field] = cnt
                frozen_z[members, field, 0] = np.log1p(cnt)
                frozen_z[members, field, 1] = np.log1p(gap / DELTA0)
                frozen_z[members, field, 2] = absent
                agent_stats[members, field, 0] = np.log1p(cnt)
                agent_stats[members, field, 1] = mean_amount
                agent_stats[members, field, 2] = np.log1p(gap / DELTA0)
                agent_stats[members, field, 3] = absent

        if path is not None:
            np.savez(path, count=count, agent_stats=agent_stats, frozen_z=frozen_z)
        return count, agent_stats, frozen_z

    # ------------------------------------------------------------------ 历史查询

    def _history(self, center: int, field: int) -> np.ndarray:
        """``RecentTop_b A_{g(i,f),f}(t_i)``：窗口内按事件时间降序取前 b 条（式 9）。

        预算恒为 ``self.b``，与视图无关：v4.2 §3.2.2 要求弱/强视图从**同一** ``H_if`` 出发，
        视图差异只来自历史边对丢弃与输入遮蔽。
        """
        budget = int(self.b)
        proxy_id = int(self.proxy_ids[center, field])
        keys = self._keys[field]
        index = int(np.searchsorted(keys, proxy_id))
        if index >= keys.size or int(keys[index]) != proxy_id:
            return np.empty(0, dtype=np.int64)
        start = int(self._starts[field][index])
        stop = int(self._starts[field][index + 1])
        members = self._order[field][start:stop]
        if members.size == 0:
            return members
        t_member = self.times[members]
        target_time = self.times[center]
        lo = int(np.searchsorted(t_member, target_time - self.window, side="right"))
        hi = int(np.searchsorted(t_member, target_time, side="left"))
        candidates = members[lo:hi]
        if candidates.size == 0 or budget <= 0:
            return np.empty(0, dtype=np.int64)
        # members 已按 (time, id) 升序；tail(b) 即时间降序 + ID 降序
        return np.asarray(candidates[-budget:], dtype=np.int64)

    # ------------------------------------------------------------------ 诊断

    def history_capacity_gap(self) -> list[float]:
        """A1 诊断：E[log(1+c) - log(1+min(c,b))]，统计口径与图内可见历史的差。"""
        gaps: list[float] = []
        for field in range(self.num_fields):
            c = self.count[:, field].astype(np.float64)
            gaps.append(float(np.mean(np.log1p(c) - np.log1p(np.minimum(c, self.b)))))
        return gaps

    # ------------------------------------------------------------------ 批构造

    def sample_batch(
        self,
        targets: np.ndarray,
        edge_drop: float = 0.0,
        feature_mask: float = 0.0,
        seed: int | None = None,
    ) -> V2Batch:
        rng = np.random.default_rng(seed)
        targets = np.asarray(targets, dtype=np.int64)

        x_rows: list[np.ndarray] = []
        node_types: list[int] = []
        graph_ids: list[int] = []
        proxy_global: list[int] = []
        edge_src: list[int] = []
        edge_dst: list[int] = []
        edge_type: list[int] = []
        edge_attr: list[np.ndarray] = []
        edge_time: list[float] = []
        target_local: list[int] = []
        labels: list[int] = []
        labeled_flags: list[bool] = []

        for graph_id, center in enumerate(targets.tolist()):
            center_local = len(node_types)
            target_local.append(center_local)
            # 必须 copy：行索引是视图，遮蔽增广会原地改写训练特征矩阵
            x_rows.append(self._transaction_row(center))
            node_types.append(0)
            graph_ids.append(graph_id)
            center_time = self.times[center]

            pending: list[tuple[int, int, int]] = []  # (global_j, field, proxy_local)

            for field in range(self.num_fields):
                if bool(self.missing[center, field]):
                    continue  # 全组缺失：不建代理、不建边（式 3）

                # 先定 H_if：式 (6) 的代理特征需要 c^sel / c^omit 的拆分
                history = self._history(center, field)
                c_total = float(self.count[center, field])
                c_sel = float(history.size)
                c_omit = max(c_total - c_sel, 0.0)
                stats = self.agent_stats[center, field]  # [log1p(c), ā, log1p(Δ/Δ0), δ]

                proxy_local = len(node_types)
                row = np.zeros(self.max_input_dim, dtype=np.float32)
                row[:5] = np.array(
                    [
                        np.log1p(c_sel),
                        np.log1p(c_omit),
                        stats[1],
                        stats[2],
                        stats[3],
                    ],
                    dtype=np.float32,
                )
                x_rows.append(row)
                node_types.append(1)
                graph_ids.append(graph_id)
                proxy_global.append(proxy_local)

                zi = self.frozen_z[center, field]
                edge_src.append(center_local)
                edge_dst.append(proxy_local)
                edge_type.append(field * 2)
                edge_attr.append(zi)
                edge_time.append(0.0)
                edge_src.append(proxy_local)
                edge_dst.append(center_local)
                edge_type.append(field * 2 + 1)
                edge_attr.append(zi)
                edge_time.append(0.0)

                for node in history.tolist():
                    pending.append((node, field, proxy_local))

            # 历史交易节点去重：同一交易被多个字段选中时复用节点、保留各组边对
            local_of: dict[int, int] = {}
            for node, field, proxy_local in pending:
                if node not in local_of:
                    local_of[node] = len(node_types)
                    x_rows.append(self._transaction_row(node))
                    node_types.append(0)
                    graph_ids.append(graph_id)
                local_j = local_of[node]
                # 两条方向一起保留或删除（式 11 的 ξ_{ijf}）
                if edge_drop > 0 and rng.random() < edge_drop:
                    continue
                zj = self.frozen_z[node, field]
                delta_t = float(center_time - self.times[node])
                edge_src.append(local_j)
                edge_dst.append(proxy_local)
                edge_type.append(field * 2)
                edge_attr.append(zj)
                edge_time.append(delta_t)
                edge_src.append(proxy_local)
                edge_dst.append(local_j)
                edge_type.append(field * 2 + 1)
                edge_attr.append(zj)
                edge_time.append(delta_t)

            # 仅遮蔽非目标节点的输入坐标（proxy 的 4 维与交易特征都已就位）
            if feature_mask > 0:
                for local_j in local_of.values():
                    width = self.input_dims[0]
                    mask = rng.random(width) < feature_mask
                    if mask.any():
                        x_rows[local_j][mask] = 0.0

            labels.append(int(self.labels[center]))
            labeled_flags.append(bool(self.labeled_mask[center]))

        x = torch.from_numpy(np.stack(x_rows)).float()
        return V2Batch(
            x=x,
            node_type=torch.tensor(node_types, dtype=torch.long),
            edge_index=torch.tensor([edge_src, edge_dst], dtype=torch.long).reshape(2, -1),
            edge_type=torch.tensor(edge_type, dtype=torch.long),
            edge_attr=torch.from_numpy(
                np.stack(edge_attr) if edge_attr else np.zeros((0, 3), dtype=np.float32)
            ).float(),
            edge_time=torch.tensor(edge_time, dtype=torch.float32),
            target_index=torch.tensor(target_local, dtype=torch.long),
            target_label=torch.tensor(labels, dtype=torch.float32),
            target_is_labeled=torch.tensor(labeled_flags, dtype=torch.bool),
            graph_id=torch.tensor(graph_ids, dtype=torch.long),
            proxy_index=torch.tensor(proxy_global, dtype=torch.long),
            num_fields=self.num_fields,
        )

    # ------------------------------------------------------------------ 视图

    def sample_view(
        self,
        targets: np.ndarray,
        edge_drop: float,
        feature_mask: float,
        seed: int | None = None,
    ) -> V2Batch:
        """弱/强视图：共用同一 ``H_if``，逐边对丢弃 + 遮蔽非目标输入（式 11）。"""
        return self.sample_batch(
            targets,
            edge_drop=edge_drop,
            feature_mask=feature_mask,
            seed=seed,
        )


# --------------------------------------------------------------------------- 工厂


def is_temporal(dataset, config: dict) -> bool:
    """``dataset.temporal`` 显式声明优先；否则看数据结构（有 times 且与 labels 等长）。"""
    dataset_cfg = config.get("dataset", {})
    if "temporal" in dataset_cfg:
        return bool(dataset_cfg["temporal"])
    data = getattr(dataset, "data", dataset)
    times = getattr(data, "times", None)
    labels = getattr(data, "labels", None)
    if times is None or labels is None:
        return False
    return len(np.asarray(times).reshape(-1)) == len(np.asarray(labels).reshape(-1))


def make_graph_builder(dataset, config: dict):
    """按配置与数据结构分派到静态 / 时序构造器。"""
    graph_cfg = config.get("graph", {})
    budget = int(graph_cfg.get("history_candidates", 50))
    if is_temporal(dataset, config):
        return V2TemporalGraphBuilder(
            dataset,
            b=budget,
            window=graph_cfg.get("history_window_seconds"),
            standardize=bool(graph_cfg.get("standardize", False)),
            add_missing_indicator=bool(graph_cfg.get("missing_indicator", True)),
            cache_dir=graph_cfg.get("stats_cache_dir"),
            feature_clip=graph_cfg.get("feature_clip"),
        )
    relations = config["dataset"].get("relations")
    if relations is None:
        raise ValueError("静态数据集需要在 dataset.relations 给出关系矩阵名")
    return V2StaticGraphBuilder(
        dataset,
        feature_dim=int(np.asarray(dataset.data.features).shape[1]),
        num_fields=len(relations),
        b=budget,
        standardize=bool(graph_cfg.get("standardize", True)),
        feature_clip=graph_cfg.get("feature_clip"),
    )


__all__ = [
    "V2Batch",
    "V2StaticGraphBuilder",
    "V2TemporalGraphBuilder",
    "is_temporal",
    "make_graph_builder",
]

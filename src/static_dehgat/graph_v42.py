"""v4.2 规范的候选图构造（静态数据集适配版）。

对应 ``DEHGAT_v4_2_method_EN_revised.md``：

* §3.1.2 字段组 → 静态图上的三种关系 ``net_upu / net_usu / net_uvu`` 视为三个字段组；
* §3.1.3 + 式 (5)(6) 代理特征 → ``x_p = [log(1+c^sel), log(1+c^omit), ā, log(1+Δ/Δ0), δ]``，
  五维。静态数据没有金额与时间，``ā``、``Δ`` 两维固定为 0，但 **c^sel / c^omit 的拆分保留**：
  ``c^sel = min(deg, b)``、``c^omit = max(deg - b, 0)``，使「图里放了多少 / 全窗口还有多少」
  在特征上可观测（v4.2 §3.1.3 的覆盖分解）；
* §3.1.4 双向查询边 → 每个（中心, 字段）建一个代理节点，关系数 ``2|F|``；
* §3.2.1 候选图 → ``V = {中心} ∪ {代理} ∪ H_if``，``|V| ≤ 1 + F(1+b)``。静态数据没有时间戳，
  ``H_if`` 用**查询固定**的确定性置换取前 b 个（以 (center, field) 为种子），
  既不复刻「最近 b 条」的时间语义，也不随训练迭代或视图变化；
* §3.2.2 弱/强视图 → 两视图共用同一个 ``H_if``（不再对强视图折半预算），只在历史边对丢弃
  与输入遮蔽强度上不同（式 11 的 ξ 与 Mask）。

冻结边属性 ``z_{jf}`` 在静态图上取 ``[log(1+deg_f(j)), 0, 0]``：度数由完整关系矩阵算出，
与采样、增广无关，符合「交易 j 到达时计算并冻结」的语义。

本模块只读取数据集的划分结果与关系矩阵。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch


@dataclass
class V42Batch:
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

    def to(self, device: torch.device | str) -> "V42Batch":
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
        return V42Batch(num_fields=self.num_fields, **kw)

    @property
    def num_graphs(self) -> int:
        return int(self.target_index.numel())

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])


class V42GraphBuilder:
    """在静态关系图上前向构造 v4.1 的局部候选图与两种视图。"""

    def __init__(
        self,
        dataset,
        feature_dim: int,
        num_fields: int = 3,
        b: int = 50,
        standardize: bool = True,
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
    ) -> V42Batch:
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
            x_rows.append(self.x_transaction[center].copy())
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
                    x_rows.append(self.x_transaction[node].copy())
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
        batch = V42Batch(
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

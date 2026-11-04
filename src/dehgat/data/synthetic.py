from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

from .batch import TypedGraphBatch


@dataclass
class SyntheticTemporalData:
    transaction_x: np.ndarray
    labels: np.ndarray
    times: np.ndarray
    proxy_ids: np.ndarray
    split: dict[str, np.ndarray]
    labeled_mask: np.ndarray


class SyntheticTemporalDataset:
    """A compact transaction stream used to check the full training path."""

    node_types = {"transaction": 0, "proxy": 1}
    relations = {"transaction_to_proxy": 0, "proxy_to_transaction": 1}

    def __init__(self, config: dict, seed: int) -> None:
        dataset_config = config["dataset"]
        rng = np.random.default_rng(seed)
        n = int(dataset_config["num_transactions"])
        p = int(dataset_config["num_proxy_values"])
        d = int(dataset_config["transaction_feature_dim"])
        fraud_ratio = float(dataset_config["fraud_ratio"])

        times = np.cumsum(rng.integers(30, 600, size=n)).astype(np.float32)
        proxy_ids = rng.integers(0, p, size=n, endpoint=False)
        latent_proxy_risk = rng.beta(0.7, 5.0, size=p)
        transaction_x = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
        amount_signal = rng.lognormal(2.5, 0.8, size=n).astype(np.float32)
        transaction_x[:, 0] = np.log1p(amount_signal)
        transaction_x[:, 1] = latent_proxy_risk[proxy_ids]
        burst = np.zeros(n, dtype=np.float32)
        last_seen = np.full(p, -1, dtype=np.int64)
        for i, proxy_id in enumerate(proxy_ids):
            previous = last_seen[proxy_id]
            if previous >= 0:
                burst[i] = np.exp(-(times[i] - times[previous]) / 3600.0)
            last_seen[proxy_id] = i
        transaction_x[:, 2] = burst
        logits = (
            -4.0
            + 2.8 * transaction_x[:, 1]
            + 1.2 * transaction_x[:, 2]
            + 0.45 * transaction_x[:, 0]
            + 0.35 * transaction_x[:, 3]
        )
        raw_prob = 1.0 / (1.0 + np.exp(-logits))
        threshold = np.quantile(raw_prob, 1.0 - fraud_ratio)
        labels = (raw_prob >= threshold).astype(np.int64)

        train_end = int(n * float(dataset_config["train_ratio"]))
        val_end = train_end + int(n * float(dataset_config["validation_ratio"]))
        split = {
            "train": np.arange(0, train_end, dtype=np.int64),
            "validation": np.arange(train_end, val_end, dtype=np.int64),
            "test": np.arange(val_end, n, dtype=np.int64),
        }
        labeled_mask = np.zeros(n, dtype=bool)
        train_indices = split["train"]
        label_rate = float(dataset_config["label_rate"])
        for cls in (0, 1):
            cls_indices = train_indices[labels[train_indices] == cls]
            count = max(1, int(round(len(cls_indices) * label_rate)))
            chosen = rng.choice(cls_indices, size=min(count, len(cls_indices)), replace=False)
            labeled_mask[chosen] = True

        self.data = SyntheticTemporalData(
            transaction_x=transaction_x,
            labels=labels,
            times=times,
            proxy_ids=proxy_ids,
            split=split,
            labeled_mask=labeled_mask,
        )
        self.history_window = float(dataset_config["history_window_seconds"])
        self.recent_neighbors = int(dataset_config["recent_neighbors_per_proxy"])
        self.max_feature_dim = d
        self.input_dims = {0: d, 1: 4}
        self.num_node_types = 2
        self.num_relations = 2
        self.edge_attr_dim = 4
        self._proxy_history = self._build_proxy_history(proxy_ids)

    @staticmethod
    def _build_proxy_history(proxy_ids: np.ndarray) -> dict[int, np.ndarray]:
        history: dict[int, list[int]] = {}
        for index, proxy_id in enumerate(proxy_ids.tolist()):
            history.setdefault(proxy_id, []).append(index)
        return {key: np.asarray(value, dtype=np.int64) for key, value in history.items()}

    def indices(self, split: str) -> np.ndarray:
        return self.data.split[split]

    def labels(self, indices: Iterable[int]) -> np.ndarray:
        index_array = np.asarray(list(indices), dtype=np.int64)
        return self.data.labels[index_array]

    def _history_before(self, target: int) -> np.ndarray:
        proxy_id = int(self.data.proxy_ids[target])
        candidates = self._proxy_history[proxy_id]
        stop = np.searchsorted(candidates, target, side="left")
        candidates = candidates[:stop]
        if candidates.size == 0:
            return candidates
        time_cutoff = self.data.times[target] - self.history_window
        first = np.searchsorted(self.data.times[candidates], time_cutoff, side="left")
        candidates = candidates[first:]
        return candidates[-self.recent_neighbors :]

    def sample_batch(
        self,
        targets: np.ndarray,
        feature_mask_rate: float = 0.0,
        edge_drop_rate: float = 0.0,
        seed: int | None = None,
    ) -> TypedGraphBatch:
        rng = np.random.default_rng(seed)
        all_x: list[np.ndarray] = []
        all_types: list[int] = []
        all_graph_ids: list[int] = []
        edge_sources: list[int] = []
        edge_targets: list[int] = []
        edge_types: list[int] = []
        edge_attrs: list[np.ndarray] = []
        edge_time_delta: list[float] = []
        target_local_indices: list[int] = []
        labels: list[int] = []
        labeled_flags: list[bool] = []

        for graph_id, target in enumerate(targets.tolist()):
            history = self._history_before(target)
            target_node = len(all_x)
            target_x = self.data.transaction_x[target].copy()
            if feature_mask_rate > 0:
                mask = rng.random(target_x.shape[0]) < feature_mask_rate
                target_x[mask] = 0.0
            all_x.append(target_x)
            all_types.append(self.node_types["transaction"])
            all_graph_ids.append(graph_id)
            target_local_indices.append(target_node)

            proxy_node = len(all_x)
            proxy_count = float(history.size)
            if history.size:
                historical_amount = self.data.transaction_x[history, 0]
                mean_amount = float(historical_amount.mean())
                last_gap = float(self.data.times[target] - self.data.times[history[-1]])
            else:
                mean_amount = 0.0
                last_gap = self.history_window
            proxy_x = np.zeros(self.max_feature_dim, dtype=np.float32)
            proxy_x[:4] = np.asarray(
                [np.log1p(proxy_count), mean_amount, np.log1p(last_gap), float(history.size == 0)],
                dtype=np.float32,
            )
            all_x.append(proxy_x)
            all_types.append(self.node_types["proxy"])
            all_graph_ids.append(graph_id)

            local_edges: list[tuple[int, int, int, np.ndarray, float]] = []
            query_attr = np.asarray(
                [self.data.transaction_x[target, 0], np.log1p(proxy_count), np.log1p(last_gap), 0.0],
                dtype=np.float32,
            )
            local_edges.append((target_node, proxy_node, 0, query_attr, 0.0))
            local_edges.append((proxy_node, target_node, 1, query_attr, 0.0))

            for historical_index in history.tolist():
                history_node = len(all_x)
                history_x = self.data.transaction_x[historical_index].copy()
                if feature_mask_rate > 0:
                    mask = rng.random(history_x.shape[0]) < feature_mask_rate
                    history_x[mask] = 0.0
                all_x.append(history_x)
                all_types.append(self.node_types["transaction"])
                all_graph_ids.append(graph_id)
                delta = float(self.data.times[target] - self.data.times[historical_index])
                attr = np.asarray(
                    [self.data.transaction_x[historical_index, 0], np.log1p(proxy_count), np.log1p(delta), 0.0],
                    dtype=np.float32,
                )
                local_edges.append((history_node, proxy_node, 0, attr, delta))
                local_edges.append((proxy_node, history_node, 1, attr, delta))

            for source, destination, relation, attr, delta in local_edges:
                if edge_drop_rate > 0 and rng.random() < edge_drop_rate:
                    continue
                edge_sources.append(source)
                edge_targets.append(destination)
                edge_types.append(relation)
                edge_attrs.append(attr)
                edge_time_delta.append(delta)

            labels.append(int(self.data.labels[target]))
            labeled_flags.append(bool(self.data.labeled_mask[target]))

        x = torch.from_numpy(np.stack(all_x)).float()
        edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
        return TypedGraphBatch(
            x=x,
            node_type=torch.tensor(all_types, dtype=torch.long),
            edge_index=edge_index,
            edge_type=torch.tensor(edge_types, dtype=torch.long),
            edge_attr=torch.from_numpy(np.stack(edge_attrs)).float(),
            edge_time_delta=torch.tensor(edge_time_delta, dtype=torch.float32),
            target_index=torch.tensor(target_local_indices, dtype=torch.long),
            target_label=torch.tensor(labels, dtype=torch.float32),
            target_is_labeled=torch.tensor(labeled_flags, dtype=torch.bool),
            graph_id=torch.tensor(all_graph_ids, dtype=torch.long),
        )

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

from .batch import TypedGraphBatch


@dataclass
class ReviewGraphData:
    features: np.ndarray
    labels: np.ndarray
    relations: list[sp.csr_matrix]
    relation_names: list[str]
    split: dict[str, np.ndarray]
    labeled_mask: np.ndarray


class ReviewFraudDataset:
    """Load YelpChi or Amazon and sample relation-aware ego graphs."""

    def __init__(self, config: dict, seed: int, label_rate: float | None = None) -> None:
        dataset_config = config["dataset"]
        raw_path = Path(dataset_config["raw_path"])
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {raw_path}. Run scripts/download_datasets.py first."
            )
        mat = loadmat(raw_path)
        features = mat["features"]
        if sp.issparse(features):
            features = features.toarray()
        features = np.asarray(features, dtype=np.float32)
        labels = np.asarray(mat["label"]).reshape(-1).astype(np.int64)
        relation_names = list(dataset_config["relations"])
        relations = [mat[name].tocsr().astype(np.float32) for name in relation_names]
        eligible = np.arange(len(labels), dtype=np.int64)
        unlabeled_prefix = int(dataset_config.get("unlabeled_prefix", 0))
        if unlabeled_prefix > 0:
            eligible = eligible[eligible >= unlabeled_prefix]

        train_indices, holdout = train_test_split(
            eligible,
            train_size=float(dataset_config["train_ratio"]),
            stratify=labels[eligible],
            random_state=seed,
        )
        validation_fraction = float(dataset_config["validation_ratio"]) / (
            float(dataset_config["validation_ratio"]) + float(dataset_config["test_ratio"])
        )
        validation_indices, test_indices = train_test_split(
            holdout,
            train_size=validation_fraction,
            stratify=labels[holdout],
            random_state=seed,
        )
        split = {
            "train": np.sort(train_indices),
            "validation": np.sort(validation_indices),
            "test": np.sort(test_indices),
        }
        chosen_rate = float(
            label_rate
            if label_rate is not None
            else dataset_config.get("label_rate", dataset_config.get("label_rates", [0.1])[0])
        )
        labeled_mask = np.zeros(len(labels), dtype=bool)
        rng = np.random.default_rng(seed)
        for cls in (0, 1):
            candidates = split["train"][labels[split["train"]] == cls]
            count = max(1, int(round(len(candidates) * chosen_rate)))
            selected = rng.choice(candidates, size=min(count, len(candidates)), replace=False)
            labeled_mask[selected] = True

        self.data = ReviewGraphData(
            features=features,
            labels=labels,
            relations=relations,
            relation_names=relation_names,
            split=split,
            labeled_mask=labeled_mask,
        )
        self.fanout = int(dataset_config.get("fanout_per_relation", 12))
        self.ego_hops = int(dataset_config.get("ego_hops", 2))
        self.input_dims = {0: features.shape[1]}
        self.max_feature_dim = features.shape[1]
        self.num_node_types = 1
        self.num_relations = len(relations)
        self.edge_attr_dim = int(config["model"]["edge_attr_dim"])

    def indices(self, split: str) -> np.ndarray:
        return self.data.split[split]

    def labels(self, indices: np.ndarray) -> np.ndarray:
        return self.data.labels[np.asarray(indices, dtype=np.int64)]

    def _sample_neighbors(
        self, node: int, relation: sp.csr_matrix, rng: np.random.Generator
    ) -> np.ndarray:
        start, stop = relation.indptr[node], relation.indptr[node + 1]
        neighbors = relation.indices[start:stop]
        if neighbors.size <= self.fanout:
            return neighbors
        return np.sort(rng.choice(neighbors, size=self.fanout, replace=False))

    def sample_batch(
        self,
        targets: np.ndarray,
        feature_mask_rate: float = 0.0,
        edge_drop_rate: float = 0.0,
        seed: int | None = None,
    ) -> TypedGraphBatch:
        rng = np.random.default_rng(seed)
        all_x: list[np.ndarray] = []
        all_graph_ids: list[int] = []
        edge_sources: list[int] = []
        edge_targets: list[int] = []
        edge_types: list[int] = []
        edge_attrs: list[np.ndarray] = []
        edge_time: list[float] = []
        target_local_indices: list[int] = []
        labels: list[int] = []
        labeled_flags: list[bool] = []

        for graph_id, target in enumerate(np.asarray(targets, dtype=np.int64).tolist()):
            selected = {target}
            frontier = {target}
            sampled_edges: set[tuple[int, int, int]] = set()
            for _ in range(self.ego_hops):
                next_frontier: set[int] = set()
                for source_node in frontier:
                    for relation_id, relation in enumerate(self.data.relations):
                        neighbors = self._sample_neighbors(source_node, relation, rng)
                        for neighbor in neighbors.tolist():
                            sampled_edges.add((source_node, int(neighbor), relation_id))
                            selected.add(int(neighbor))
                            next_frontier.add(int(neighbor))
                frontier = next_frontier
                if not frontier:
                    break

            ordered_nodes = [target] + sorted(selected - {target})
            local_map = {global_id: local_id + len(all_x) for local_id, global_id in enumerate(ordered_nodes)}
            target_local_indices.append(local_map[target])
            for global_id in ordered_nodes:
                feature = self.data.features[global_id].copy()
                if feature_mask_rate > 0:
                    feature[rng.random(feature.shape[0]) < feature_mask_rate] = 0.0
                all_x.append(feature)
                all_graph_ids.append(graph_id)

            for source, destination, relation_id in sampled_edges:
                if source not in local_map or destination not in local_map:
                    continue
                if edge_drop_rate > 0 and rng.random() < edge_drop_rate:
                    continue
                edge_sources.append(local_map[source])
                edge_targets.append(local_map[destination])
                edge_types.append(relation_id)
                edge_attrs.append(np.zeros(self.edge_attr_dim, dtype=np.float32))
                edge_time.append(0.0)

            if not sampled_edges:
                edge_sources.append(local_map[target])
                edge_targets.append(local_map[target])
                edge_types.append(0)
                edge_attrs.append(np.zeros(self.edge_attr_dim, dtype=np.float32))
                edge_time.append(0.0)

            labels.append(int(self.data.labels[target]))
            labeled_flags.append(bool(self.data.labeled_mask[target]))

        return TypedGraphBatch(
            x=torch.from_numpy(np.stack(all_x)).float(),
            node_type=torch.zeros(len(all_x), dtype=torch.long),
            edge_index=torch.tensor([edge_sources, edge_targets], dtype=torch.long),
            edge_type=torch.tensor(edge_types, dtype=torch.long),
            edge_attr=torch.from_numpy(np.stack(edge_attrs)).float(),
            edge_time_delta=torch.tensor(edge_time, dtype=torch.float32),
            target_index=torch.tensor(target_local_indices, dtype=torch.long),
            target_label=torch.tensor(labels, dtype=torch.float32),
            target_is_labeled=torch.tensor(labeled_flags, dtype=torch.bool),
            graph_id=torch.tensor(all_graph_ids, dtype=torch.long),
        )

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dehgat.utils import ensure_dir, write_json
from .batch import TypedGraphBatch


PROXY_ORDER = ["card", "address", "email", "device", "product"]


def _stable_token_frame(frame: pd.DataFrame, fields: list[str]) -> tuple[pd.Series, pd.Series]:
    """Build stable proxy keys while keeping a dedicated missing token."""
    available = [field for field in fields if field in frame.columns]
    if not available:
        token = pd.Series("<MISSING>", index=frame.index, dtype="string")
        missing = pd.Series(True, index=frame.index)
        return token, missing
    values = frame[available].astype("string").fillna("<MISSING>")
    missing = values.eq("<MISSING>").all(axis=1)
    token = values.agg("|".join, axis=1)
    return token, missing


def _frequency_encode(train: pd.Series, full: pd.Series) -> tuple[np.ndarray, dict[str, float]]:
    """Fit category frequencies on the training period and map unseen values to zero."""
    train_tokens = train.astype("string").fillna("<MISSING>")
    full_tokens = full.astype("string").fillna("<MISSING>")
    frequencies = train_tokens.value_counts(dropna=False) / max(1, len(train_tokens))
    mapping = {str(key): float(value) for key, value in frequencies.items()}
    encoded = full_tokens.map(frequencies).fillna(0.0).to_numpy(dtype=np.float32)
    return encoded, mapping


def _load_frame(dataset_config: dict) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read either the original competition files or a public Parquet table."""
    raw_format = str(dataset_config.get("raw_format", "csv")).lower()
    source: dict[str, Any] = {"raw_format": raw_format}
    if raw_format == "parquet":
        raw_path = Path(dataset_config["raw_path"])
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Missing {raw_path}. Run scripts/download_datasets.py --ieee-cis-hf first."
            )
        try:
            frame = pd.read_parquet(raw_path)
        except ImportError as exc:
            raise RuntimeError(
                "Parquet support requires pyarrow. Install the parquet extra with "
                "`pip install -e .[parquet]` or install pyarrow directly."
            ) from exc
        source["raw_path"] = str(raw_path)
    elif raw_format == "csv":
        raw_dir = Path(dataset_config["raw_dir"])
        transaction_path = raw_dir / "train_transaction.csv"
        identity_path = raw_dir / "train_identity.csv"
        if not transaction_path.exists():
            raise FileNotFoundError(
                f"Missing {transaction_path}. Download the Kaggle competition files first."
            )
        transaction = pd.read_csv(transaction_path)
        if identity_path.exists():
            identity = pd.read_csv(identity_path)
            frame = transaction.merge(
                identity,
                on=dataset_config["transaction_id_column"],
                how="left",
                validate="one_to_one",
                suffixes=("", "_identity"),
            )
        else:
            frame = transaction
        source["transaction_path"] = str(transaction_path)
        source["identity_path"] = str(identity_path) if identity_path.exists() else None
    else:
        raise ValueError(f"Unsupported raw_format: {raw_format}")

    aliases = dict(dataset_config.get("column_aliases", {}))
    rename_map = {old: new for old, new in aliases.items() if old in frame.columns}
    frame = frame.rename(columns=rename_map)
    requested_drop = list(dataset_config.get("drop_columns", []))
    dropped = [column for column in requested_drop if column in frame.columns]
    if dropped:
        frame = frame.drop(columns=dropped)
    source["column_aliases_applied"] = rename_map
    source["dropped_columns"] = dropped
    return frame, source


def prepare_ieee_cis(config: dict, force: bool = False) -> dict[str, Any]:
    """Prepare chronological transaction arrays and proxy indexes."""
    dataset_config = config["dataset"]
    processed_dir = ensure_dir(dataset_config["processed_dir"])
    marker = processed_dir / "metadata.json"
    if marker.exists() and not force:
        with marker.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    frame, source_metadata = _load_frame(dataset_config)
    id_column = dataset_config["transaction_id_column"]
    time_column = dataset_config["time_column"]
    label_column = dataset_config["label_column"]
    amount_column = dataset_config["amount_column"]
    required = [id_column, time_column, label_column, amount_column]
    missing_required = [column for column in required if column not in frame.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    frame = frame.sort_values([time_column, id_column], kind="mergesort").reset_index(drop=True)
    n = len(frame)
    train_end = int(n * float(dataset_config["train_ratio"]))
    validation_end = train_end + int(n * float(dataset_config["validation_ratio"]))
    train_indices = np.arange(0, train_end, dtype=np.int64)

    excluded = {id_column, time_column, label_column}
    feature_columns = [column for column in frame.columns if column not in excluded]
    numeric_columns = [
        column for column in feature_columns if pd.api.types.is_numeric_dtype(frame[column])
    ]
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]

    feature_matrix = np.zeros((n, len(feature_columns)), dtype=np.float32)
    preprocessing: dict[str, Any] = {"numeric": {}, "categorical": {}}
    for output_index, column in enumerate(feature_columns):
        if column in numeric_columns:
            train_values = pd.to_numeric(frame.iloc[train_indices][column], errors="coerce")
            median = float(train_values.median()) if train_values.notna().any() else 0.0
            filled_train = train_values.fillna(median)
            mean = float(filled_train.mean())
            std = float(filled_train.std(ddof=0))
            if not np.isfinite(std) or std < 1e-8:
                std = 1.0
            full_values = pd.to_numeric(frame[column], errors="coerce").fillna(median)
            feature_matrix[:, output_index] = ((full_values.to_numpy() - mean) / std).astype(np.float32)
            preprocessing["numeric"][column] = {"median": median, "mean": mean, "std": std}
        else:
            encoded, mapping = _frequency_encode(frame.iloc[train_indices][column], frame[column])
            feature_matrix[:, output_index] = encoded
            preprocessing["categorical"][column] = mapping

    amount_log = np.log1p(
        pd.to_numeric(frame[amount_column], errors="coerce").fillna(0.0).clip(lower=0.0)
    ).to_numpy(dtype=np.float32)
    labels = frame[label_column].to_numpy(dtype=np.int64)
    times = frame[time_column].to_numpy(dtype=np.float64)
    transaction_ids = frame[id_column].to_numpy(dtype=np.int64)

    proxy_ids = np.zeros((n, len(PROXY_ORDER)), dtype=np.int64)
    proxy_missing = np.zeros((n, len(PROXY_ORDER)), dtype=bool)
    proxy_counts: dict[str, int] = {}
    proxy_tokens_metadata: dict[str, str] = {}
    for proxy_index, proxy_name in enumerate(PROXY_ORDER):
        fields = list(dataset_config["proxy_fields"][proxy_name])
        tokens, missing = _stable_token_frame(frame, fields)
        codes, uniques = pd.factorize(tokens, sort=True)
        proxy_ids[:, proxy_index] = codes.astype(np.int64)
        proxy_missing[:, proxy_index] = missing.to_numpy(dtype=bool)
        proxy_counts[proxy_name] = int(len(uniques))
        proxy_tokens_metadata[proxy_name] = "|".join(fields)

    split_train = np.arange(0, train_end, dtype=np.int64)
    split_validation = np.arange(train_end, validation_end, dtype=np.int64)
    split_test = np.arange(validation_end, n, dtype=np.int64)

    np.save(processed_dir / "transaction_features.npy", feature_matrix)
    np.save(processed_dir / "labels.npy", labels)
    np.save(processed_dir / "times.npy", times)
    np.save(processed_dir / "amount_log.npy", amount_log)
    np.save(processed_dir / "transaction_ids.npy", transaction_ids)
    np.save(processed_dir / "proxy_ids.npy", proxy_ids)
    np.save(processed_dir / "proxy_missing.npy", proxy_missing)
    np.save(processed_dir / "split_train.npy", split_train)
    np.save(processed_dir / "split_validation.npy", split_validation)
    np.save(processed_dir / "split_test.npy", split_test)
    write_json(preprocessing, processed_dir / "preprocessing.json")

    split_stats: dict[str, dict[str, float | int]] = {}
    for name, indices in {
        "train": split_train,
        "validation": split_validation,
        "test": split_test,
    }.items():
        split_labels = labels[indices]
        split_stats[name] = {
            "transactions": int(len(indices)),
            "fraud": int(split_labels.sum()),
            "fraud_rate": float(split_labels.mean()),
        }

    relation_counts = {f"transaction_to_{name}": int(n) for name in PROXY_ORDER}
    relation_counts.update({f"{name}_to_transaction": int(n) for name in PROXY_ORDER})
    metadata = {
        "source": source_metadata,
        "transactions": int(n),
        "fraud": int(labels.sum()),
        "fraud_rate": float(labels.mean()),
        "input_fields_after_drop": int(len(frame.columns)),
        "model_feature_dim": int(feature_matrix.shape[1]),
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "time_min": float(times.min()),
        "time_max": float(times.max()),
        "time_span_seconds": float(times.max() - times.min()),
        "split": split_stats,
        "proxy_counts": proxy_counts,
        "proxy_field_groups": proxy_tokens_metadata,
        "relation_edge_counts": relation_counts,
        "total_directed_edges": int(sum(relation_counts.values())),
    }
    write_json(metadata, marker)
    return metadata


@dataclass
class IEEECISData:
    transaction_features: np.ndarray
    labels: np.ndarray
    times: np.ndarray
    amount_log: np.ndarray
    transaction_ids: np.ndarray
    proxy_ids: np.ndarray
    proxy_missing: np.ndarray
    split: dict[str, np.ndarray]
    labeled_mask: np.ndarray


class TemporalIEEECISDataset:
    """Sample target-centered temporal heterogeneous graphs without future events."""

    def __init__(self, config: dict, seed: int, label_rate: float = 0.10) -> None:
        dataset_config = config["dataset"]
        processed_dir = Path(dataset_config["processed_dir"])
        if not (processed_dir / "metadata.json").exists():
            prepare_ieee_cis(config)
        transaction_features = np.load(processed_dir / "transaction_features.npy", mmap_mode="r")
        labels = np.load(processed_dir / "labels.npy", mmap_mode="r")
        times = np.load(processed_dir / "times.npy", mmap_mode="r")
        amount_log = np.load(processed_dir / "amount_log.npy", mmap_mode="r")
        transaction_ids = np.load(processed_dir / "transaction_ids.npy", mmap_mode="r")
        proxy_ids = np.load(processed_dir / "proxy_ids.npy", mmap_mode="r")
        proxy_missing = np.load(processed_dir / "proxy_missing.npy", mmap_mode="r")
        split = {
            name: np.load(processed_dir / f"split_{name}.npy")
            for name in ("train", "validation", "test")
        }
        labeled_mask = np.zeros(len(labels), dtype=bool)
        rng = np.random.default_rng(seed)
        for cls in (0, 1):
            candidates = split["train"][labels[split["train"]] == cls]
            count = max(1, int(round(len(candidates) * label_rate)))
            selected = rng.choice(candidates, size=min(count, len(candidates)), replace=False)
            labeled_mask[selected] = True
        self.data = IEEECISData(
            transaction_features=transaction_features,
            labels=labels,
            times=times,
            amount_log=amount_log,
            transaction_ids=transaction_ids,
            proxy_ids=proxy_ids,
            proxy_missing=proxy_missing,
            split=split,
            labeled_mask=labeled_mask,
        )
        self.history_window = float(dataset_config["history_window_seconds"])
        self.recent_neighbors = int(dataset_config["recent_neighbors_per_proxy"])
        self.max_proxies = int(dataset_config["max_proxy_nodes_per_transaction"])
        self.max_feature_dim = max(int(transaction_features.shape[1]), 4)
        self.input_dims = {0: int(transaction_features.shape[1])}
        for proxy_type in range(1, len(PROXY_ORDER) + 1):
            self.input_dims[proxy_type] = 4
        self.num_node_types = 1 + len(PROXY_ORDER)
        self.num_relations = len(PROXY_ORDER) * 2
        self.edge_attr_dim = int(config["model"]["edge_attr_dim"])
        self._history = self._build_history()

    def _build_history(self) -> list[dict[int, np.ndarray]]:
        histories: list[dict[int, list[int]]] = [dict() for _ in PROXY_ORDER]
        for transaction_index in range(len(self.data.labels)):
            for proxy_type in range(len(PROXY_ORDER)):
                proxy_id = int(self.data.proxy_ids[transaction_index, proxy_type])
                histories[proxy_type].setdefault(proxy_id, []).append(transaction_index)
        return [
            {key: np.asarray(value, dtype=np.int64) for key, value in relation.items()}
            for relation in histories
        ]

    def indices(self, split: str) -> np.ndarray:
        return self.data.split[split]

    def labels(self, indices: np.ndarray) -> np.ndarray:
        return np.asarray(self.data.labels[np.asarray(indices, dtype=np.int64)])

    def _history_before(self, target: int, proxy_type: int, proxy_id: int) -> np.ndarray:
        candidates = self._history[proxy_type][proxy_id]
        target_time = float(self.data.times[target])
        candidate_times = np.asarray(self.data.times[candidates])
        stop = np.searchsorted(candidate_times, target_time, side="left")
        candidates = candidates[:stop]
        if candidates.size == 0:
            return candidates
        cutoff = target_time - self.history_window
        first = np.searchsorted(np.asarray(self.data.times[candidates]), cutoff, side="left")
        return candidates[first:][-self.recent_neighbors :]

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
        edge_deltas: list[float] = []
        target_local: list[int] = []
        target_labels: list[int] = []
        labeled_flags: list[bool] = []

        for graph_id, target in enumerate(np.asarray(targets, dtype=np.int64).tolist()):
            target_node = len(all_x)
            target_feature = np.zeros(self.max_feature_dim, dtype=np.float32)
            transaction_feature = np.asarray(self.data.transaction_features[target], dtype=np.float32).copy()
            if feature_mask_rate > 0:
                transaction_feature[rng.random(transaction_feature.shape[0]) < feature_mask_rate] = 0.0
            target_feature[: transaction_feature.shape[0]] = transaction_feature
            all_x.append(target_feature)
            all_types.append(0)
            all_graph_ids.append(graph_id)
            target_local.append(target_node)

            for proxy_type, _proxy_name in enumerate(PROXY_ORDER):
                proxy_id = int(self.data.proxy_ids[target, proxy_type])
                history = self._history_before(target, proxy_type, proxy_id)
                proxy_node = len(all_x)
                if history.size:
                    mean_amount = float(np.asarray(self.data.amount_log[history]).mean())
                    last_gap = float(self.data.times[target] - self.data.times[history[-1]])
                else:
                    mean_amount = 0.0
                    last_gap = self.history_window
                proxy_feature = np.zeros(self.max_feature_dim, dtype=np.float32)
                proxy_feature[:4] = np.asarray(
                    [
                        np.log1p(history.size),
                        mean_amount,
                        np.log1p(last_gap),
                        float(self.data.proxy_missing[target, proxy_type]),
                    ],
                    dtype=np.float32,
                )
                all_x.append(proxy_feature)
                all_types.append(proxy_type + 1)
                all_graph_ids.append(graph_id)

                query_attr = np.asarray(
                    [
                        float(self.data.amount_log[target]),
                        np.log1p(history.size),
                        np.log1p(last_gap),
                        float(self.data.proxy_missing[target, proxy_type]),
                    ],
                    dtype=np.float32,
                )
                local_edges = [
                    (target_node, proxy_node, proxy_type * 2, query_attr, 0.0),
                    (proxy_node, target_node, proxy_type * 2 + 1, query_attr, 0.0),
                ]
                for historical_index in history.tolist():
                    history_node = len(all_x)
                    history_feature = np.zeros(self.max_feature_dim, dtype=np.float32)
                    transaction_feature = np.asarray(
                        self.data.transaction_features[historical_index], dtype=np.float32
                    ).copy()
                    if feature_mask_rate > 0:
                        transaction_feature[
                            rng.random(transaction_feature.shape[0]) < feature_mask_rate
                        ] = 0.0
                    history_feature[: transaction_feature.shape[0]] = transaction_feature
                    all_x.append(history_feature)
                    all_types.append(0)
                    all_graph_ids.append(graph_id)
                    delta = float(self.data.times[target] - self.data.times[historical_index])
                    edge_attr = np.asarray(
                        [
                            float(self.data.amount_log[historical_index]),
                            np.log1p(history.size),
                            np.log1p(delta),
                            float(self.data.proxy_missing[historical_index, proxy_type]),
                        ],
                        dtype=np.float32,
                    )
                    local_edges.append((history_node, proxy_node, proxy_type * 2, edge_attr, delta))
                    local_edges.append((proxy_node, history_node, proxy_type * 2 + 1, edge_attr, delta))
                for source, destination, relation, attr, delta in local_edges:
                    if edge_drop_rate > 0 and rng.random() < edge_drop_rate:
                        continue
                    edge_sources.append(source)
                    edge_targets.append(destination)
                    edge_types.append(relation)
                    edge_attrs.append(attr)
                    edge_deltas.append(delta)

            target_labels.append(int(self.data.labels[target]))
            labeled_flags.append(bool(self.data.labeled_mask[target]))

        return TypedGraphBatch(
            x=torch.from_numpy(np.stack(all_x)).float(),
            node_type=torch.tensor(all_types, dtype=torch.long),
            edge_index=torch.tensor([edge_sources, edge_targets], dtype=torch.long),
            edge_type=torch.tensor(edge_types, dtype=torch.long),
            edge_attr=torch.from_numpy(np.stack(edge_attrs)).float(),
            edge_time_delta=torch.tensor(edge_deltas, dtype=torch.float32),
            target_index=torch.tensor(target_local, dtype=torch.long),
            target_label=torch.tensor(target_labels, dtype=torch.float32),
            target_is_labeled=torch.tensor(labeled_flags, dtype=torch.bool),
            graph_id=torch.tensor(all_graph_ids, dtype=torch.long),
        )

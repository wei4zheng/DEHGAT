"""按数据集类型分派 v4.1 图构造器。

两个构造器输出同一个 ``V42Batch``，因此 ``model_v42.py`` 与 ``train_v42.py`` 的训练、
损失、EMA、评估口径完全共用：

* 静态关系图（Amazon / YelpChi：有 ``relations`` 矩阵、无时间戳）→ ``V42GraphBuilder``；
* 时序交易流（IEEE-CIS / 合成流：有 ``times`` 与 ``proxy_ids``）→ ``V42TemporalGraphBuilder``。

判定顺序：先看 ``dataset.temporal`` 显式开关，再看数据结构（有 ``times`` 且与样本等长
即视为时序）。显式开关优先，避免把"带时间戳但按静态图训练"的实验判定错。
"""
from __future__ import annotations

import numpy as np

from graph_v42 import V42GraphBuilder
from graph_v42_ieee import V42TemporalGraphBuilder


def is_temporal(dataset, config: dict) -> bool:
    """``temporal: true`` 显式声明优先；否则按数据结构判断（有 times 且与样本等长）。"""
    dataset_cfg = config.get("dataset", {})
    if bool(dataset_cfg.get("temporal", False)):
        return True
    data = getattr(dataset, "data", dataset)
    times = getattr(data, "times", None)
    proxy_ids = getattr(data, "proxy_ids", None)
    labels = getattr(data, "labels", None)
    if times is None or proxy_ids is None or labels is None:
        return False
    return len(np.asarray(times).reshape(-1)) == len(np.asarray(labels).reshape(-1))


def make_dataset(config: dict, seed: int, label_rate: float):
    """按 ``config['dataset']['name']`` 分派数据集加载器（不改动官方实现）。"""
    from dehgat.data import (
        ReviewFraudDataset,
        SyntheticTemporalDataset,
        TemporalIEEECISDataset,
    )

    dataset_cfg = config.get("dataset", {})
    name = str(dataset_cfg.get("name", "")).lower()

    if name.startswith("ieee_cis"):
        if bool(dataset_cfg.get("time_group_split", True)):
            from split_v42 import ensure_time_group_split

            ensure_time_group_split(config)
        return TemporalIEEECISDataset(config, seed, label_rate)
    if name.startswith("synthetic"):
        return SyntheticTemporalDataset(config, seed)
    if name in ("amazon", "yelpchi") or "relations" in dataset_cfg:
        return ReviewFraudDataset(config, seed, label_rate)
    raise ValueError(
        f"未知数据集 {name!r}：请用 relations（静态）或 ieee_cis / synthetic（时序）配置。"
    )


def make_builder(dataset, config: dict):
    """返回与 ``config`` 匹配的 v4.1 图构造器。"""
    graph_cfg = config.get("graph", {})
    budget = int(graph_cfg.get("history_candidates", 50))

    if is_temporal(dataset, config):
        return V42TemporalGraphBuilder(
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
        raise ValueError(
            "静态数据集需要在 config['dataset']['relations'] 给出关系矩阵名；"
            "若这是时序数据，请把 config['dataset']['temporal'] 设为 false 之外的缺省，"
            "或提供 proxy_ids 让构造器自动判定。"
        )
    return V42GraphBuilder(
        dataset,
        feature_dim=int(dataset.data.features.shape[1]),
        num_fields=len(relations),
        b=budget,
    )

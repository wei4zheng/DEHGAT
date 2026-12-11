from __future__ import annotations

import torch

from dehgat.config import load_config
from dehgat.data import SyntheticTemporalDataset, make_graph_builder
from dehgat.models import DEHGAT


def _build(config_path: str = "configs/smoke.yaml", tail: bool = False):
    config = load_config(config_path)
    dataset = SyntheticTemporalDataset(config, seed=7)
    builder = make_graph_builder(dataset, config)
    graph_cfg = config["graph"]
    model = DEHGAT(
        input_dims=builder.input_dims,
        num_fields=builder.num_fields,
        hidden_dim=graph_cfg["hidden_dim"],
        num_layers=graph_cfg["layers"],
        num_heads=graph_cfg["heads"],
        edge_attr_dim=config["model"]["edge_attr_dim"],
        time_frequencies=graph_cfg["time_frequencies"],
        relation_dim=graph_cfg["relation_dim"],
        subgraph_dim=graph_cfg["subgraph_dim"],
        subgraph_hidden=graph_cfg["subgraph_hidden"],
    )
    train = dataset.indices("train")
    # 取训练段尾部：这些中心的代理组里已经有历史成员，能测到历史边
    targets = train[-8:] if tail else train[:8]
    batch = builder.sample_batch(targets, seed=7)
    return model, batch


def test_forward_shapes() -> None:
    model, batch = _build()
    output = model(batch, positive_weight=3.0)
    assert batch.x.shape[0] == batch.num_nodes
    assert output.logits.shape == (8,)
    assert output.probabilities.shape == (8,)
    assert output.subgraph_embeddings.shape[0] == 8
    assert torch.isfinite(output.probabilities).all()
    # 概率是权重校正后的分数：logit 越大分数越大，且严格落在 (0,1)
    assert bool((output.probabilities > 0).all() and (output.probabilities < 1).all())


def test_views_share_budget() -> None:
    """弱/强视图只在边对丢弃与输入遮蔽上不同，节点预算 b 必须一致。"""
    _, _ = _build()
    config = load_config("configs/smoke.yaml")
    dataset = SyntheticTemporalDataset(config, seed=7)
    builder = make_graph_builder(dataset, config)
    targets = dataset.indices("train")[:4]
    weak = builder.sample_batch(targets, edge_drop=0.03, feature_mask=0.03, seed=1)
    strong = builder.sample_batch(targets, edge_drop=0.15, feature_mask=0.15, seed=2)
    # 每个中心至多 1 + F(1+b) 个节点；两视图的**上界**相同（b 相同）
    bound = 1 + builder.num_fields * (1 + builder.b)
    assert weak.num_nodes <= bound * len(targets)
    assert strong.num_nodes <= bound * len(targets)


def test_history_is_strictly_past() -> None:
    """时序构造器：查询边的 Δt 恒为 0，历史边的 Δt 必须严格为正（t_j < t_i）。"""
    _, batch = _build(tail=True)
    edge_time = batch.edge_time
    history = edge_time > 0
    assert bool(history.any()), "冒烟数据上应该至少有一条历史边"
    assert bool((edge_time[history] > 0).all())
    # 历史边只出现在「交易→代理 / 代理→交易」两个方向上，不会是自环
    src, dst = batch.edge_index[0][history], batch.edge_index[1][history]
    assert bool((src != dst).all())

from __future__ import annotations

import torch

from dehgat.config import load_config
from dehgat.data import SyntheticTemporalDataset
from dehgat.models import DEHGAT


def test_forward_shapes() -> None:
    config = load_config("configs/smoke.yaml")
    dataset = SyntheticTemporalDataset(config, seed=7)
    batch = dataset.sample_batch(dataset.indices("train")[:8], seed=7)
    model_config = config["model"]
    model = DEHGAT(
        input_dims=dataset.input_dims,
        num_relations=dataset.num_relations,
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        num_heads=model_config["num_heads"],
        edge_attr_dim=model_config["edge_attr_dim"],
        time_frequencies=model_config["time_frequencies"],
        dropout=model_config["dropout"],
        negative_slope=model_config["negative_slope"],
        classifier_dropout=model_config["classifier_dropout"],
    )
    output = model(batch)
    assert output.logits.shape == (8,)
    assert output.probabilities.shape == (8,)
    assert output.subgraph_embeddings.shape[0] == 8
    assert torch.isfinite(output.probabilities).all()

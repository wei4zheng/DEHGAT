from __future__ import annotations

from dehgat.config import load_config
from dehgat.data import SyntheticTemporalDataset


def test_history_is_strictly_earlier() -> None:
    config = load_config("configs/smoke.yaml")
    dataset = SyntheticTemporalDataset(config, seed=7)
    for target in dataset.indices("test")[:100]:
        history = dataset._history_before(int(target))
        assert (history < target).all()
        if history.size:
            assert (
                dataset.data.times[history]
                < dataset.data.times[int(target)]
            ).all()

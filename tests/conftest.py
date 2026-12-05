import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def prices():
    """Marche aléatoire OHLCV synthétique (sur ~4 ans de jours ouvrés)."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=1000)
    close = 70 * np.exp(np.cumsum(rng.normal(0.0002, 0.02, len(idx))))
    open_ = close * (1 + rng.normal(0, 0.005, len(idx)))
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close) * 1.005,
         "low": np.minimum(open_, close) * 0.995, "close": close, "volume": 1e5},
        index=pd.Index(idx, name="date"),
    )

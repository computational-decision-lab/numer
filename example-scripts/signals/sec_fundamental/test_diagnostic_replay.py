import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnostic_replay import _churn_metrics


def test_churn_metrics_uses_adjacent_dates_and_common_assets() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-03",
                    "2024-01-03",
                ]
            ),
            "numerai_ticker": ["A", "B", "C"] * 3,
            "signal": [1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0],
        }
    )

    result = _churn_metrics(frame, ["signal"], min_assets=3)

    assert result["n_assets"].tolist() == [3, 3]
    assert result["raw_rank_churn"].tolist() == [2.0, 0.0]

"""An invented archive with every series that the composition and the bond ladders read."""

from pathlib import Path

import pandas as pd

from pension_vs_etf import composition

SVENSSON = {"beta0": 3.0, "beta1": 0.0, "beta2": 0.0, "beta3": 0.0, "tau1": 2.0, "tau2": 5.0}


def write_series(path: Path, values: pd.Series) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("date,level\n" + "".join(f"{d:%Y-%m-%d},{v}\n" for d, v in values.items()))


def invented_archive(tmp_path: Path, start: str = "2000-11-01", end: str = "2002-03-29"):
    """Flat yield curves, steadily rising equity indexes and prices; returns (root, config)."""
    root = tmp_path / "data"
    days = pd.bdate_range(start, end)
    months = pd.date_range(start, end, freq="ME")
    rows = []
    for number, series_id in enumerate(composition.SERIES_USED):
        if series_id.startswith("ecb_svensson"):
            values = pd.Series(SVENSSON[series_id.rsplit("_", 1)[-1]], index=days)
        elif series_id.startswith("msci_"):
            values = pd.Series(100 * 1.0002 ** pd.RangeIndex(len(days)) * (1 + number / 100),
                               index=days)
        elif series_id == composition.HICP:
            values = pd.Series(100 * 1.002 ** pd.RangeIndex(len(months)), index=months)
        elif series_id in ("ust_3m", "ust_1y"):
            values = pd.Series(1.0, index=days)
        elif series_id == "ecb_yield_curve_aaa_3m":
            values = pd.Series(2.0, index=days)
        else:
            values = pd.Series(3.0, index=days)
        write_series(root / "x" / f"{series_id}.csv", values)
        rows.append(f"{series_id},x/{series_id}.csv,Test,open,invented")
    config = tmp_path / "series.csv"
    config.write_text("id,path,source,use,description\n" + "\n".join(rows) + "\n")
    return root, config

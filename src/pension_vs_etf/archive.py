"""Read series from the private market-historical-data archive.

The archive keeps every series in a CSV file with the header `date,level`, ISO dates in
ascending order and one value per line. This module finds the archive, reads those files into
pandas Series and checks the series listed in `config/series.csv`. It never writes to the
archive.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath

import pandas as pd

ENV_VAR = "MARKET_DATA_DIR"
DEFAULT_DATA_DIR = Path("..", "market-historical-data", "data")
DEFAULT_CONFIG = Path("config", "series.csv")
HEADER = "date,level"
CONFIG_FIELDS = ["id", "path", "source", "use", "description"]
# open: the source's terms allow publishing what is derived from it, with attribution.
# personal: personal use only; never publish series or tables derived from it.
USES = ("open", "personal")


class ArchiveError(Exception):
    """A series file or the configuration does not have the expected format."""


@dataclass(frozen=True)
class SeriesSpec:
    """One series of `config/series.csv`."""

    id: str
    path: str  # relative to the archive's data folder, with forward slashes
    source: str
    use: str
    description: str


@dataclass(frozen=True)
class Status:
    """What `check` found for one configured series."""

    spec: SeriesSpec
    first: date | None = None
    last: date | None = None
    rows: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def data_dir(path: str | os.PathLike[str] | None = None) -> Path:
    """The archive's data folder: `path` when given, else $MARKET_DATA_DIR, else the default
    `../market-historical-data/data`."""
    if path:
        return Path(path)
    from_env = os.environ.get(ENV_VAR)
    return Path(from_env) if from_env else DEFAULT_DATA_DIR


def read_series(path: Path) -> pd.Series:
    """Read a `date,level` file into a float Series indexed by date and named after the file."""
    with open(path, newline="") as file:
        header = file.readline().rstrip("\r\n")
    if header != HEADER:
        raise ArchiveError(f"{path}: expected the header {HEADER!r}, found {header!r}")
    frame = pd.read_csv(path, dtype={"date": str})
    try:
        dates = pd.to_datetime(frame["date"], format="%Y-%m-%d")
        levels = pd.to_numeric(frame["level"], errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise ArchiveError(f"{path}: {exc}") from exc
    index = pd.DatetimeIndex(dates, name="date")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ArchiveError(f"{path}: the dates must be unique and in ascending order")
    return pd.Series(levels.to_numpy(), index=index, name=path.stem)


def load_specs(path: Path = DEFAULT_CONFIG) -> dict[str, SeriesSpec]:
    """Read the configured series, keyed by id."""
    specs: dict[str, SeriesSpec] = {}
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != CONFIG_FIELDS:
            raise ArchiveError(f"{path}: expected the columns {','.join(CONFIG_FIELDS)}")
        for line, row in enumerate(reader, 2):
            spec = SeriesSpec(**row)
            where = f"{path}:{line}"
            if spec.id in specs:
                raise ArchiveError(f"{where}: the id {spec.id!r} is listed twice")
            if spec.use not in USES:
                raise ArchiveError(f"{where}: use must be one of {', '.join(USES)}")
            relative = PurePosixPath(spec.path)
            if relative.is_absolute() or ".." in relative.parts or "\\" in spec.path:
                raise ArchiveError(f"{where}: the path must be relative to the data folder")
            specs[spec.id] = spec
    return specs


def load(spec: SeriesSpec, root: Path) -> pd.Series:
    """The series of a configured id, named after the id."""
    return read_series(root / spec.path).rename(spec.id)


def check(specs: list[SeriesSpec], root: Path) -> list[Status]:
    """Read every configured series and report its dates, or why it cannot be used."""
    statuses = []
    for spec in specs:
        path = root / spec.path
        if not path.is_file():
            statuses.append(Status(spec, error="missing"))
            continue
        try:
            series = read_series(path)
        except ArchiveError as exc:
            statuses.append(Status(spec, error=str(exc)))
            continue
        if series.empty:
            statuses.append(Status(spec, error="no values"))
            continue
        statuses.append(Status(spec, series.index[0].date(), series.index[-1].date(),
                               len(series)))
    return statuses

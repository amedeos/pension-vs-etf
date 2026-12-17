"""Offline tests of the archive reader. Every value here is invented."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from pension_vs_etf import archive, cli

REPOSITORY_CONFIG = Path(__file__).resolve().parents[1] / "config" / "series.csv"


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def config(path: Path, *rows: str) -> Path:
    return write(path, "id,path,source,use,description\n" + "".join(f"{r}\n" for r in rows))


# --- the archive folder -------------------------------------------------------------------------


def test_data_dir_prefers_the_argument_then_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(archive.ENV_VAR, str(tmp_path / "from-env"))
    assert archive.data_dir(tmp_path / "given") == tmp_path / "given"
    assert archive.data_dir() == tmp_path / "from-env"
    monkeypatch.delenv(archive.ENV_VAR)
    assert archive.data_dir() == Path("..", "market-historical-data", "data")


# --- series files -------------------------------------------------------------------------------


def test_read_series_returns_floats_indexed_by_date(tmp_path):
    path = write(tmp_path / "TEST.csv", "date,level\n2020-01-02,100.0\n2020-01-03,101.5\n")
    series = archive.read_series(path)
    assert series.name == "TEST"
    assert list(series.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    assert series.dtype == float
    assert series.iloc[-1] == 101.5


@pytest.mark.parametrize("text", [
    "day,value\n2020-01-02,1.0\n",
    "date,level\n2020-01-03,1.0\n2020-01-02,2.0\n",
    "date,level\n2020-01-02,1.0\n2020-01-02,2.0\n",
    "date,level\n02/01/2020,1.0\n",
    "date,level\n2020-01-02,n.d.\n",
])
def test_read_series_rejects_files_that_break_the_format(tmp_path, text):
    with pytest.raises(archive.ArchiveError):
        archive.read_series(write(tmp_path / "BAD.csv", text))


# --- configuration ------------------------------------------------------------------------------


def test_the_repository_configuration_is_valid():
    specs = archive.load_specs(REPOSITORY_CONFIG)
    assert "msci_world_netr_eur" in specs
    assert specs["fonte_dinamico_quota"].use == "personal"


@pytest.mark.parametrize("row", [
    "a,x/A.csv,Test,public,unknown use",
    "a,/abs/A.csv,Test,open,absolute path",
    "a,../A.csv,Test,open,outside the data folder",
])
def test_load_specs_rejects_invalid_rows(tmp_path, row):
    with pytest.raises(archive.ArchiveError):
        archive.load_specs(config(tmp_path / "series.csv", row))


def test_load_specs_rejects_duplicate_ids(tmp_path):
    path = config(tmp_path / "series.csv", "a,x/A.csv,Test,open,one", "a,x/B.csv,Test,open,two")
    with pytest.raises(archive.ArchiveError, match="twice"):
        archive.load_specs(path)


# --- check --------------------------------------------------------------------------------------


@pytest.fixture
def small_archive(tmp_path):
    root = tmp_path / "data"
    write(root / "x" / "GOOD.csv", "date,level\n2020-01-02,1.0\n2020-01-03,1.1\n")
    write(root / "x" / "BAD.csv", "day,value\n2020-01-02,1.0\n")
    path = config(tmp_path / "series.csv", "good,x/GOOD.csv,Test,open,readable",
                  "bad,x/BAD.csv,Test,personal,wrong header",
                  "gone,x/GONE.csv,Test,open,not in the archive")
    return root, path


def test_check_reports_dates_and_problems(small_archive):
    root, path = small_archive
    statuses = {s.spec.id: s for s in archive.check(list(archive.load_specs(path).values()), root)}
    good = statuses["good"]
    assert (good.first, good.last, good.rows, good.ok) == (date(2020, 1, 2), date(2020, 1, 3), 2,
                                                           True)
    assert statuses["gone"].error == "missing"
    assert "header" in statuses["bad"].error


def test_load_names_the_series_after_its_id(small_archive):
    root, path = small_archive
    assert archive.load(archive.load_specs(path)["good"], root).name == "good"


def test_cli_check_exit_codes(small_archive, tmp_path, capsys):
    root, path = small_archive
    assert cli.main(["--data-dir", str(root), "--config", str(path), "check"]) == 1
    assert "3 series checked" in capsys.readouterr().out
    only_good = config(tmp_path / "good.csv", "good,x/GOOD.csv,Test,open,readable")
    assert cli.main(["--data-dir", str(root), "--config", str(only_good), "check"]) == 0
    assert cli.main(["--data-dir", str(tmp_path / "nowhere"), "--config", str(path),
                     "check"]) == 2

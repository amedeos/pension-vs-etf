"""Command line entry point: `pension-vs-etf`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from pension_vs_etf import archive, bonds


def _archive_root(args: argparse.Namespace) -> Path | None:
    root = archive.data_dir(args.data_dir)
    if not root.is_dir():
        print(f"error: the archive folder {root} does not exist; pass --data-dir or set "
              f"{archive.ENV_VAR}", file=sys.stderr)
        return None
    return root


def check(args: argparse.Namespace) -> int:
    """Check that every configured series is in the archive and can be read."""
    root = _archive_root(args)
    if root is None:
        return 2
    specs = archive.load_specs(args.config)
    statuses = archive.check(list(specs.values()), root)
    width = max(len(spec_id) for spec_id in specs)
    for status in statuses:
        if status.ok:
            print(f"{status.spec.id:<{width}}  {status.first} .. {status.last}  "
                  f"{status.rows:>6} rows  {status.spec.use}")
        else:
            print(f"{status.spec.id:<{width}}  {status.error}")
    problems = sum(not status.ok for status in statuses)
    print(f"{len(statuses)} series checked in {root}, {problems} with problems")
    return 1 if problems else 0


def bond_ladders(args: argparse.Namespace) -> int:
    """Write the daily index of every bond ladder and print its calendar-year returns."""
    root = _archive_root(args)
    if root is None:
        return 2
    specs = archive.load_specs(args.config)
    folder = args.output / "bonds"
    folder.mkdir(parents=True, exist_ok=True)
    years = {}
    for name, build in bonds.LADDERS.items():
        returns = bonds.from_first_return(build(specs, root).rename(name))
        levels = bonds.to_levels(returns)
        path = folder / f"{name}.csv"
        levels.rename("level").to_csv(path, index_label="date", date_format="%Y-%m-%d")
        print(f"{name}: {levels.index[0].date()} .. {levels.index[-1].date()}, "
              f"{len(levels)} dates -> {path}")
        years[name] = bonds.calendar_year_returns(returns)
    table = pd.DataFrame(years)
    print("\ncalendar-year returns in percent (the first and last years may be partial)")
    print((100 * table).round(2).to_string(na_rep="-"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pension-vs-etf",
        description="Compare Fon.Te. Dinamico with ETF savings plans on MSCI World and ACWI.")
    parser.add_argument("--data-dir", help=(
        f"the data folder of the market-historical-data archive (default: ${archive.ENV_VAR}, "
        f"or {archive.DEFAULT_DATA_DIR})"))
    parser.add_argument("--config", type=Path, default=archive.DEFAULT_CONFIG,
                        help=f"the configured series (default: {archive.DEFAULT_CONFIG})")
    commands = parser.add_subparsers(dest="command", required=True)
    check_parser = commands.add_parser(
        "check", help="check that every configured series is in the archive")
    check_parser.set_defaults(func=check)
    bonds_parser = commands.add_parser(
        "bonds", help="daily returns of the government bond ladders, written to OUTPUT/bonds")
    bonds_parser.add_argument("--output", type=Path, default=Path("output"),
                              help="folder for the results (default: output, ignored by git)")
    bonds_parser.set_defaults(func=bond_ladders)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (archive.ArchiveError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

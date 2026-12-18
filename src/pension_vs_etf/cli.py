"""Command line entry point: `pension-vs-etf`."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path

import pandas as pd

from pension_vs_etf import archive, bonds, composition, simulation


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


def _history(args: argparse.Namespace, parameters: simulation.Parameters,
             root: Path) -> pd.DataFrame:
    specs = archive.load_specs(args.config)
    return composition.component_returns(specs, root, parameters.history_start,
                                         parameters.history_end)


def _yearly(returns: pd.DataFrame) -> pd.DataFrame:
    return (1 + returns).groupby(returns.index.year).prod() - 1


def history_command(args: argparse.Namespace) -> int:
    """Write the monthly history of the composition and print its calendar-year returns."""
    root = _archive_root(args)
    if root is None:
        return 2
    parameters = simulation.load_parameters(args.parameters)
    components = _history(args, parameters, root)
    table = composition.history(components)
    folder = args.output / "history"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "monthly.csv"
    components.join(table[["fund", "government"]]).to_csv(path, date_format="%Y-%m")
    print(f"{len(table)} months, {table.index[0]:%Y-%m} .. {table.index[-1]:%Y-%m} -> {path}")
    print("\ncalendar-year returns in percent")
    print((100 * _yearly(table[["fund", "world", "acwi", "inflation"]])).round(2).to_string())
    growth = (1 + table).prod() ** (12 / len(table)) - 1
    print("\naverage yearly return: " + ", ".join(
        f"{column} {100 * growth[column]:.2f}%" for column in ("fund", "world", "acwi",
                                                               "inflation")))
    return 0


VARIANTS = ("base", "credit-as-government", "fund-ter")


def run_settings(args: argparse.Namespace, parameters: simulation.Parameters, workers: int,
                 table: pd.DataFrame) -> dict:
    """The settings of a run, as strict JSON: the income tax brackets as in the parameters
    file, finite limits plus the top rate."""
    values = dataclasses.asdict(parameters)
    brackets = values["rules"].pop("brackets")
    values["rules"]["brackets"] = [list(bracket) for bracket in brackets[:-1]]
    values["rules"]["top_rate"] = brackets[-1][1]
    return {"variant": args.variant, "deterministic": args.deterministic, "workers": workers,
            "history": [f"{table.index[0]:%Y-%m}", f"{table.index[-1]:%Y-%m}"], **values}


def simulate_command(args: argparse.Namespace) -> int:
    """Run the Monte Carlo simulation, write its tables and charts and print a summary."""
    root = _archive_root(args)
    if root is None:
        return 2
    started = time.perf_counter()
    parameters = simulation.load_parameters(args.parameters)
    overrides = {key: value for key, value in (("paths", args.paths),
                                               ("batch_paths", args.batch),
                                               ("block_months", args.block),
                                               ("seed", args.seed)) if value is not None}
    parameters = simulation.check(replace(parameters, **overrides))
    workers = simulation.available_cores() if args.workers is None else args.workers
    if workers < 1:
        raise ValueError("workers must be at least 1")
    workers = min(workers, len(simulation.batch_sizes(parameters.paths, parameters.batch_paths)))
    if args.variant == "fund-ter":
        parameters = simulation.with_fund_ter(parameters)
    credit_as_government = args.variant == "credit-as-government"
    table = composition.history(_history(args, parameters, root),
                                credit_as_government=credit_as_government)
    result = simulation.run(table, parameters,
                            composition.government_share(credit_as_government),
                            deterministic=args.deterministic, workers=workers)
    name = (f"{args.variant}-deterministic" if args.deterministic
            else f"{args.variant}-block{parameters.block_months}-paths{parameters.paths}"
                 f"-batch{parameters.batch_paths}-seed{parameters.seed}")
    folder = args.output / "simulation" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps(
        run_settings(args, parameters, workers, table), indent=2, allow_nan=False) + "\n")
    tables = {
        "flows.csv": simulation.flows_table(result),
        "percentiles.csv": simulation.percentile_table(result),
        "fund_ahead.csv": simulation.lead_table(result),
        "overtaking.csv": simulation.overtaking_table(result),
    }
    for file_name, frame in tables.items():
        frame.to_csv(folder / file_name, index=False)
    charts = [] if args.no_charts else simulation.write_charts(result, folder)
    drawn = ("one path at the average returns" if args.deterministic
             else f"{parameters.paths} paths in blocks of {parameters.block_months} months "
                  f"(batches of {parameters.batch_paths}, {workers} cores)")
    print(f"{drawn}, {parameters.years} years, history {table.index[0]:%Y-%m} .. "
          f"{table.index[-1]:%Y-%m}, variant {args.variant} -> {folder}")
    print("\nyearly contributions (the fund always receives "
          f"{parameters.rules.contribution:,.0f})")
    print(tables["flows.csv"].round(2).to_string(index=False))
    for measure in simulation.MEASURES:
        print(f"\nmedians in thousands of euros ({measure}, nominal) and probability that the "
              "fund is ahead")
        print(simulation.summary(result, measure).round(3).to_string(index=False))
    for chart in charts:
        print(f"chart: {chart}")
    print(f"\n{time.perf_counter() - started:.1f} s", end="")
    own = simulation.peak_memory() / 1024 ** 3
    if own:
        print(f"; peak memory {own:.2f} GB in the main process", end="")
        if workers > 1 and not args.deterministic:
            print(f", {result.worker_peak_memory / 1024 ** 3:.2f} GB in the largest of "
                  f"{workers} workers", end="")
    print()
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
    for command, function, text in (
            ("history", history_command, "monthly history of the fund's composition and of the "
                                         "ETF indexes, written to OUTPUT/history"),
            ("simulate", simulate_command, "Monte Carlo simulation of the savings plans, "
                                           "written to OUTPUT/simulation")):
        sub = commands.add_parser(command, help=text)
        sub.add_argument("--output", type=Path, default=Path("output"),
                         help="folder for the results (default: output, ignored by git)")
        sub.add_argument("--parameters", type=Path, default=simulation.DEFAULT_PARAMETERS,
                         help=f"the parameters (default: {simulation.DEFAULT_PARAMETERS})")
        sub.set_defaults(func=function)
        if command == "simulate":
            sub.add_argument("--paths", type=int, help="number of paths")
            sub.add_argument("--batch", type=int, help="paths per batch (memory per core)")
            sub.add_argument("--workers", type=int,
                             help="processes that draw the batches (default: the cores "
                                  "available, within a container's quota)")
            sub.add_argument("--block", type=int, help="months in a bootstrap block")
            sub.add_argument("--seed", type=int, help="seed of the random generator")
            sub.add_argument("--variant", choices=VARIANTS, default="base",
                             help="credit-as-government: government bonds instead of the "
                                  "credit proxies; fund-ter: the whole TER, no fixed fee")
            sub.add_argument("--deterministic", action="store_true",
                             help="one path at the average return of every series, for checks")
            sub.add_argument("--no-charts", action="store_true", help="skip the PNG charts")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except BrokenProcessPool:
        print("error: a worker process was stopped, probably for lack of memory: lower --batch "
              "or --workers", file=sys.stderr)
        return 2
    except (archive.ArchiveError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

"""Command line entry point: `pension-vs-etf`."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import sys
import time
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path

import pandas as pd

from pension_vs_etf import archive, bonds, charts, composition, export, output, simulation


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
    years = {}
    for name, build in bonds.LADDERS.items():
        returns = bonds.from_first_return(build(specs, root).rename(name))
        levels = bonds.to_levels(returns)
        path = folder / f"{name}.csv"
        output.write_csv(levels.rename("level"), path, index_label="date",
                         date_format="%Y-%m-%d")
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
    path = output.write_csv(components.join(table[["fund", "government"]]),
                            folder / "monthly.csv", date_format="%Y-%m")
    print(f"{len(table)} months, {table.index[0]:%Y-%m} .. {table.index[-1]:%Y-%m} -> {path}")
    if not args.no_charts:
        for chart in charts.history_charts(table, folder / "charts"):
            print(f"chart: {chart}")
    print("\ncalendar-year returns in percent")
    print((100 * _yearly(table[["fund", "world", "acwi", "inflation"]])).round(2).to_string())
    growth = (1 + table).prod() ** (12 / len(table)) - 1
    print("\naverage yearly return: " + ", ".join(
        f"{column} {100 * growth[column]:.2f}%" for column in ("fund", "world", "acwi",
                                                               "inflation")))
    return 0


VARIANTS = ("base", "credit-as-government", "fund-ter")


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def _months(table: pd.DataFrame) -> tuple[str, str]:
    """The first and the last month of a monthly table."""
    return f"{table.index[0]:%Y-%m}", f"{table.index[-1]:%Y-%m}"


def run_settings(run: dict, parameters: simulation.Parameters, workers: int,
                 components: pd.DataFrame) -> dict:
    """The settings of a run, as strict JSON: what tells this `run` from the others of the same
    command, the months and a fingerprint of the monthly returns it draws from, then the
    parameters, with the income tax brackets as in the parameters file, finite limits plus the
    top rate. The fingerprint changes when a series of the archive is revised or replaced; it
    ignores differences below 1e-10, which come from rounding."""
    values = dataclasses.asdict(parameters)
    brackets = values["rules"].pop("brackets")
    values["rules"]["brackets"] = [list(bracket) for bracket in brackets[:-1]]
    values["rules"]["top_rate"] = brackets[-1][1]
    data = _fingerprint((components.round(10) + 0.0).to_csv())
    return {**run, "workers": workers, "history": list(_months(components)), "data": data,
            **values}


def run_tag(settings: dict) -> str:
    """The end of the name of a run's folder: the TER of the ETFs in percent (one number when
    they share it) and a fingerprint of the settings, data included, so that runs with other
    parameters or other data never share a folder. Left out is what cannot change the result:
    the number of workers and, when the run is deterministic, what only drives the random
    paths."""
    ignored = {"workers"}
    if settings.get("deterministic"):
        ignored |= {"paths", "batch_paths", "block_months", "seed"}
    kept = {key: value for key, value in settings.items() if key not in ignored}
    ters = dict.fromkeys(output.percent(ter) for ter in settings["etf"]["ter"].values())
    return f"ter{'-'.join(ters)}-{_fingerprint(output.json_text(kept))}"


def _settings(args: argparse.Namespace) -> tuple[simulation.Parameters, int]:
    """The parameters with the command-line overrides, and the number of worker processes."""
    parameters = simulation.load_parameters(args.parameters)
    overrides = {key: value for key, value in (("paths", args.paths),
                                               ("batch_paths", args.batch),
                                               ("block_months", getattr(args, "block", None)),
                                               ("seed", args.seed)) if value is not None}
    parameters = simulation.check(replace(parameters, **overrides))
    workers = simulation.available_cores() if args.workers is None else args.workers
    if workers < 1:
        raise ValueError("workers must be at least 1")
    workers = min(workers, len(simulation.batch_sizes(parameters.paths, parameters.batch_paths)))
    return parameters, workers


def _run(components: pd.DataFrame, parameters: simulation.Parameters, variant: str,
         workers: int, deterministic: bool = False
         ) -> tuple[pd.DataFrame, simulation.Parameters, simulation.Result]:
    """One simulation of a variant: its monthly table, its parameters and its result."""
    if variant == "fund-ter":
        parameters = simulation.with_fund_ter(parameters)
    credit_as_government = variant == "credit-as-government"
    table = composition.history(components, credit_as_government=credit_as_government)
    result = simulation.run(table, parameters,
                            composition.government_share(credit_as_government),
                            deterministic=deterministic, workers=workers)
    return table, parameters, result


def _memory(workers: int, worker_peak: float) -> str:
    own = simulation.peak_memory() / 1024 ** 3
    if not own:
        return ""
    text = f"; peak memory {own:.2f} GB in the main process"
    if workers > 1 and worker_peak:
        text += f", {worker_peak / 1024 ** 3:.2f} GB in the largest of {workers} workers"
    return text


def simulate_command(args: argparse.Namespace) -> int:
    """Run the Monte Carlo simulation, write its tables and charts and print a summary."""
    root = _archive_root(args)
    if root is None:
        return 2
    started = time.perf_counter()
    parameters, workers = _settings(args)
    components = _history(args, parameters, root)
    table, parameters, result = _run(components, parameters, args.variant, workers,
                                     args.deterministic)
    name = (f"{args.variant}-deterministic" if args.deterministic
            else f"{args.variant}-block{parameters.block_months}-paths{parameters.paths}"
                 f"-batch{parameters.batch_paths}-seed{parameters.seed}")
    history = _months(table)
    settings = run_settings({"variant": args.variant, "deterministic": args.deterministic},
                            parameters, workers, components)
    folder = args.output / "simulation" / f"{name}-{run_tag(settings)}"
    output.write_json(settings, folder / "settings.json")
    tables = {
        "flows.csv": simulation.flows_table(result),
        "percentiles.csv": simulation.percentile_table(result),
        "fund_ahead.csv": simulation.lead_table(result),
        "overtaking.csv": simulation.overtaking_table(result),
    }
    for file_name, frame in tables.items():
        output.write_csv(frame, folder / file_name, index=False)
    written = [] if args.no_charts else charts.simulation_charts(
        result, tables["fund_ahead.csv"], tables["overtaking.csv"], folder / "charts",
        charts.subtitle(result, args.variant, history, args.deterministic))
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
    for chart in written:
        print(f"chart: {chart}")
    worker_peak = 0.0 if args.deterministic else result.worker_peak_memory
    print(f"\n{time.perf_counter() - started:.1f} s{_memory(workers, worker_peak)}")
    return 0


SENSITIVITY = (  # label, variant, parameter overrides
    ("base", "base", {}),
    ("blocks of 6 months", "base", {"block_months": 6}),
    ("blocks of 24 months", "base", {"block_months": 24}),
    ("credit as government bonds", "credit-as-government", {}),
    ("fund cost: whole TER", "fund-ter", {}),
)


def _sensitivity_rows(components: pd.DataFrame, parameters: simulation.Parameters, label: str,
                      variant: str, workers: int
                      ) -> tuple[list[dict], float]:
    """The share of the paths in which the fund is ahead after the last year (net if paid out)
    in one variant, and the peak memory of a worker."""
    _, used, result = _run(components, parameters, variant, workers)
    lead = simulation.lead_table(result)
    last = lead[(lead.year == used.years) & (lead.measure == "net")]
    rows = [{"variant": label, "block_months": used.block_months, "ral": row.ral,
             "etf": row.etf, "fund_ahead": row.fund_ahead} for row in last.itertuples()]
    return rows, result.worker_peak_memory


def _sensitivity_settings(parameters: simulation.Parameters, workers: int,
                          components: pd.DataFrame, **other_runs) -> tuple[dict, str]:
    """The settings of a command that runs every variant, and the name of its folder. The
    parameters are those of the base run; every other run changes what `runs` and `other_runs`
    say. Build them before the runs, so that settings that cannot be written stop the command at
    once."""
    settings = run_settings({"runs": [{"label": label, "variant": variant, **overrides}
                                      for label, variant, overrides in SENSITIVITY],
                             **other_runs},
                            parameters, workers, components)
    return settings, (f"paths{parameters.paths}-batch{parameters.batch_paths}"
                      f"-seed{parameters.seed}-{run_tag(settings)}")


def _by_variant(frame: pd.DataFrame) -> str:
    return (100 * frame.pivot_table(index=["ral", "etf"], columns="variant", values="fund_ahead",
                                    sort=False)).round(1).to_string()


def sensitivity_command(args: argparse.Namespace) -> int:
    """Run the base simulation, its variants and the base run without five years of the history
    at a time; write and chart the share of the paths in which the fund is ahead after the last
    year, net if paid out."""
    root = _archive_root(args)
    if root is None:
        return 2
    started = time.perf_counter()
    parameters, workers = _settings(args)
    components = _history(args, parameters, root)
    periods = composition.whole_periods(components.index)
    settings, name = _sensitivity_settings(parameters, workers, components,
                                           without_years=[list(period) for period in periods])
    folder = args.output / "sensitivity" / name
    rows, worker_peak = [], 0.0
    for label, variant, overrides in SENSITIVITY:
        # One variant at a time, so that its year-end arrays are freed before the next one.
        variant_rows, peak = _sensitivity_rows(
            components, replace(parameters, **overrides), label, variant, workers)
        rows += variant_rows
        worker_peak = max(worker_peak, peak)
        print(f"{label}: done")
    frame = pd.DataFrame(rows)
    output.write_json(settings, folder / "settings.json")
    path = output.write_csv(frame, folder / "sensitivity.csv", index=False)
    text = (f"{parameters.paths:,} paths of {parameters.years} years for every variant, drawn "
            f"from {'..'.join(_months(components))}; seed {parameters.seed}. "
            f"{charts.costs_text(parameters)}")
    whole_ter = (f" The whole TER of the fund: "
                 f"{output.percent(parameters.fund_ter_management_cost)}% and no fee.")
    written = [] if args.no_charts else [
        charts.sensitivity(frame, folder / "12_sensitivity.png", text + whole_ter)]
    print(f"\nshare of the paths in which the fund is ahead after {parameters.years} years "
          f"(net if paid out) -> {path}")
    print(_by_variant(frame))
    if periods:
        print()
        # The base run comes first: the chart draws its dashed lines there.
        period_rows = [row for row in rows if row["variant"] == "base"]
        for first, last in periods:
            label = f"without {first}-{last}"
            shorter = composition.without_years(components, first, last)
            variant_rows, peak = _sensitivity_rows(shorter, parameters, label, "base", workers)
            period_rows += variant_rows
            worker_peak = max(worker_peak, peak)
            print(f"{label}: done")
        frame = pd.DataFrame(period_rows)
        path = output.write_csv(frame, folder / "history_periods.csv", index=False)
        if not args.no_charts:
            written.append(charts.sensitivity(
                frame, folder / "13_history_periods.png",
                f"The base run, drawn from a history without five years at a time. {text}",
                title="How much does the history matter?"))
        print(f"\nthe same, without five years of the history -> {path}")
        print(_by_variant(frame))
    for chart in written:
        print(f"chart: {chart}")
    print(f"\n{time.perf_counter() - started:.1f} s{_memory(workers, worker_peak)}")
    return 0


def export_command(args: argparse.Namespace) -> int:
    """Run the base simulation and its variants and write their aggregates to one JSON file,
    for an interactive web page."""
    root = _archive_root(args)
    if root is None:
        return 2
    started = time.perf_counter()
    parameters, workers = _settings(args)
    export.check_grid(parameters)
    components = _history(args, parameters, root)
    settings, name = _sensitivity_settings(parameters, workers, components)
    document = {"settings": {key: value for key, value in settings.items() if key != "workers"}}
    sensitivity, worker_peak = [], 0.0
    for label, variant, overrides in SENSITIVITY:
        # One variant at a time, so that its year-end arrays are freed before the next one.
        result = _run(components, replace(parameters, **overrides), variant, workers)[2]
        if label == "base":
            document.update(export.document(result))
        sensitivity.append({"label": label, "fund_ahead": export.last_year(result)})
        worker_peak = max(worker_peak, result.worker_peak_memory)
        del result
        print(f"{label}: done")
    document["sensitivity_last_year_net"] = sensitivity
    path = output.write_json(document, args.output / "export" / name / "results.json",
                             flat_lists=True)
    print(f"\nresults for a web page -> {path} ({path.stat().st_size / 1000:.0f} kB)")
    print(f"{time.perf_counter() - started:.1f} s{_memory(workers, worker_peak)}")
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
                                           "written to OUTPUT/simulation"),
            ("sensitivity", sensitivity_command, "the simulation with other assumptions (blocks "
                                                 "of 6 and 24 months, credit as government "
                                                 "bonds, the whole TER) and without five "
                                                 "years of the history at a time, written to "
                                                 "OUTPUT/sensitivity"),
            ("export", export_command, "the aggregates of the simulation and of its variants "
                                       "in one JSON file for a web page, written to "
                                       "OUTPUT/export")):
        sub = commands.add_parser(command, help=text)
        sub.add_argument("--output", type=Path, default=Path("output"),
                         help="folder for the results (default: output, ignored by git)")
        sub.add_argument("--parameters", type=Path, default=simulation.DEFAULT_PARAMETERS,
                         help=f"the parameters (default: {simulation.DEFAULT_PARAMETERS})")
        if command != "export":
            sub.add_argument("--no-charts", action="store_true", help="skip the PNG charts")
        sub.set_defaults(func=function)
        if command in ("simulate", "sensitivity", "export"):
            sub.add_argument("--paths", type=int, help="number of paths")
            sub.add_argument("--batch", type=int, help="paths per batch (memory per core)")
            sub.add_argument("--workers", type=int,
                             help="processes that draw the batches (default: the cores "
                                  "available, within a container's quota)")
            sub.add_argument("--seed", type=int, help="seed of the random generator")
        if command == "simulate":
            sub.add_argument("--block", type=int, help="months in a bootstrap block")
            sub.add_argument("--variant", choices=VARIANTS, default="base",
                             help="credit-as-government: government bonds instead of the "
                                  "credit proxies; fund-ter: the whole TER, no fixed fee")
            sub.add_argument("--deterministic", action="store_true",
                             help="one path at the average return of every series, for checks")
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

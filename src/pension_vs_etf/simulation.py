"""Monte Carlo simulation of 30 years of savings: Fon.Te. Dinamico against ETFs on MSCI World
and MSCI ACWI, at the same net cost for the worker.

Every path draws whole rows of the monthly history (`composition.history`) in circular blocks,
so the fund, both ETFs and inflation always move together, as they did in the same months. Each
month the plans receive their contribution at the start and earn that month's return:

- the fund pays a management cost on its assets and a fixed membership fee out of the
  contributions, and at the end of every year a tax on its result: 20% on the result of
  non-government assets, 20% on 62.5% of the result of government bonds. The tax is symmetric: a
  loss gives a tax credit, as in the fund's accounts;
- an ETF pays its TER and, at the end of every year, a stamp duty on its value.

At the end of every year each plan also has a value net of the tax due if it were paid out:
26% on the gains of an ETF, which the stamp duty paid does not reduce; for the fund, the tax on
the benefit (15%, minus 0.3 points for every year of membership after the fifteenth, at least
9%) on the deducted contributions, since its returns are taxed every year, and never on more
than the fund is worth. Real values divide by the euro area prices of the same path.

The ETF plans are computed for 1 euro a year and scaled by the contribution of each RAL: their
value, their net value and their percentiles are proportional to it.

The paths are drawn in batches, each with its own random stream spawned from the seed, and the
batches can run on several cores. A result depends on the seed, the number of paths and the batch
size, never on the number of cores; memory grows with the batch size times the cores, plus the
year-end values of every path (about 2.4 GB per million paths).
"""

from __future__ import annotations

import math
import multiprocessing
import os
import sys
import threading
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from pension_vs_etf import contributions

DEFAULT_PARAMETERS = Path("config", "simulation.toml")
ETFS = ("world", "acwi")
MEASURES = ("gross", "net")
MAX_YEARLY_COST = 0.03  # above any cost of these plans; 0.15 meant as 0.15% must not pass


@dataclass(frozen=True)
class Fund:
    management_cost: float = 0.0017
    membership_fee: float = 22.0
    tax_rate: float = 0.20
    government_taxable_share: float = 0.625
    benefit_tax_max: float = 0.15
    benefit_tax_min: float = 0.09
    benefit_tax_step: float = 0.003
    benefit_tax_after: int = 15

    def benefit_tax(self, years: np.ndarray) -> np.ndarray:
        """Tax rate on the benefit after `years` of membership."""
        reduction = self.benefit_tax_step * np.maximum(np.asarray(years) - self.benefit_tax_after,
                                                       0)
        return np.maximum(self.benefit_tax_max - reduction, self.benefit_tax_min)


@dataclass(frozen=True)
class Etf:
    ter: dict[str, float] = field(default_factory=lambda: {"world": 0.0015, "acwi": 0.0015})
    stamp_duty: float = 0.002
    gains_tax: float = 0.26


@dataclass(frozen=True)
class Parameters:
    rules: contributions.Rules = contributions.Rules()
    ral: tuple[float, ...] = (30_000.0, 40_000.0, 50_000.0, 60_000.0, 80_000.0, 100_000.0,
                              120_000.0, 150_000.0)
    fund: Fund = Fund()
    etf: Etf = Etf()
    history_start: str = "2001-01"
    history_end: str = "2026-11"
    years: int = 30
    paths: int = 10_000
    batch_paths: int = 10_000
    block_months: int = 12
    seed: int = 20261218
    percentiles: tuple[int, ...] = (5, 10, 25, 50, 75, 90, 95)
    fund_ter_management_cost: float = 0.0027


def _check_rates(parameters: Parameters) -> None:
    """Refuse rates that are not fractions, such as a TER of 0.15 meant as 0.15%, which would
    charge 15% a year. The names are those of the parameters file."""
    rules, fund, etf = parameters.rules, parameters.fund, parameters.etf
    yearly = {**{f"ter_{name}": ter for name, ter in etf.ter.items()},
              "stamp_duty": etf.stamp_duty, "management_cost": fund.management_cost,
              "fund_ter_management_cost": parameters.fund_ter_management_cost,
              "benefit_tax_step": fund.benefit_tax_step}
    for name, value in yearly.items():
        if not 0 <= value < MAX_YEARLY_COST:
            raise ValueError(f"{name} is {value}, but it must be a fraction from 0 to less than "
                             f"{MAX_YEARLY_COST} (write 0.15% as 0.0015)")
    shares = [("employer_rate", rules.employer_rate),
              ("social_security_rate", rules.social_security_rate),
              *(("a rate of the income tax brackets", rate) for _, rate in rules.brackets),
              ("tax_rate", fund.tax_rate),
              ("government_taxable_share", fund.government_taxable_share),
              ("benefit_tax_max", fund.benefit_tax_max),
              ("benefit_tax_min", fund.benefit_tax_min), ("gains_tax", etf.gains_tax)]
    for name, value in shares:
        if not 0 <= value <= 1:
            raise ValueError(f"{name} is {value}, but it must be a fraction from 0 to 1 "
                             "(write 26% as 0.26)")


def check(parameters: Parameters) -> Parameters:
    """Refuse settings that cannot give a result, or that would give a wrong one."""
    for name in ("years", "paths", "batch_paths", "block_months"):
        if getattr(parameters, name) < 1:
            raise ValueError(f"{name} must be at least 1")
    if not parameters.ral:
        raise ValueError("the RAL grid is empty")
    if len(set(parameters.ral)) < len(parameters.ral):
        raise ValueError("the RAL grid lists a value more than once")
    _check_rates(parameters)
    return parameters


def load_parameters(path: Path = DEFAULT_PARAMETERS) -> Parameters:
    with open(path, "rb") as file:
        data = tomllib.load(file)
    try:
        return check(_parameters(data))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: missing or invalid parameter: {exc}") from exc


def _month(value) -> str:
    """A month of the parameters file as 'YYYY-MM', also when it is a TOML date."""
    return str(pd.Period(str(value), freq="M"))


def _parameters(data: dict) -> Parameters:
    c, tax, fund, etf = data["contributions"], data["income_tax"], data["fund"], data["etf"]
    brackets = tuple((float(limit), float(rate)) for limit, rate in tax["brackets"])
    rules = contributions.Rules(
        contribution=float(c["annual"]), employer_rate=float(c["employer_rate"]),
        social_security_rate=float(c["social_security_rate"]),
        brackets=brackets + ((float("inf"), float(tax["top_rate"])),))
    simulation = data["simulation"]
    return Parameters(
        rules=rules,
        ral=tuple(float(ral) for ral in c["ral"]),
        fund=Fund(**{key: (int(value) if key == "benefit_tax_after" else float(value))
                     for key, value in fund.items()}),
        etf=Etf(ter={name: float(etf[f"ter_{name}"]) for name in ETFS},
                stamp_duty=float(etf["stamp_duty"]), gains_tax=float(etf["gains_tax"])),
        history_start=_month(data["history"]["start"]),
        history_end=_month(data["history"]["end"]),
        years=int(simulation["years"]), paths=int(simulation["paths"]),
        batch_paths=int(simulation.get("batch_paths", Parameters.batch_paths)),
        block_months=int(simulation["block_months"]), seed=int(simulation["seed"]),
        percentiles=tuple(int(p) for p in simulation["percentiles"]),
        fund_ter_management_cost=float(data["variants"]["fund_ter_management_cost"]))


def with_fund_ter(parameters: Parameters) -> Parameters:
    """The variant that charges the whole TER on the assets and no membership fee."""
    fund = replace(parameters.fund, management_cost=parameters.fund_ter_management_cost,
                   membership_fee=0.0)
    return replace(parameters, fund=fund)


# --- paths --------------------------------------------------------------------------------------


def block_indices(rows: int, paths: int, months: int, block: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Row numbers of `paths` paths of `months` months, made of blocks of consecutive rows that
    wrap around the end of the history (a circular block bootstrap)."""
    if rows < 1 or block < 1:
        raise ValueError("the history and the blocks must have at least one month")
    blocks = -(-months // block)
    starts = rng.integers(0, rows, size=(paths, blocks))
    rows_of_blocks = (starts[:, :, None] + np.arange(block)[None, None, :]) % rows
    return rows_of_blocks.reshape(paths, blocks * block)[:, :months]


def bootstrap(history: pd.DataFrame | dict[str, np.ndarray], paths: int, months: int,
              block: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Every column of the history on the same resampled months."""
    columns = {name: np.asarray(history[name]) for name in history}
    rows = block_indices(len(next(iter(columns.values()))), paths, months, block, rng)
    return {name: values[rows] for name, values in columns.items()}


def constant(history: pd.DataFrame, months: int) -> dict[str, np.ndarray]:
    """One path where every column earns its geometric mean every month, for checks. The
    government part keeps its average share of the fund's return."""
    growth = (1 + history).prod() ** (1 / len(history)) - 1
    path = {column: np.full((1, months), growth[column]) for column in history.columns}
    share = history["government"].mean() / history["fund"].mean()
    path["government"] = path["fund"] * share
    return path


# --- the plans ----------------------------------------------------------------------------------


def fund_plan(fund_returns: np.ndarray, government_returns: np.ndarray, contribution: float,
              fund: Fund, government_share: float) -> dict[str, np.ndarray]:
    """Year-end values of the fund, before and after the tax on the benefit, and the yearly tax
    paid so far (a loss gives a credit, so it can fall): arrays of shape (paths, years)."""
    paths, months = fund_returns.shape
    years = months // 12
    invested = (contribution - fund.membership_fee) / 12
    # As in the fund's accounts (2025 financial statements), the government part of the result
    # is what the government bonds actually earned, not their share of the assets.
    government_rate = fund.tax_rate * fund.government_taxable_share
    value, tax_paid = np.zeros(paths), np.zeros(paths)
    gross, tax = np.empty((paths, years)), np.empty((paths, years))
    result_government, result_other = np.zeros(paths), np.zeros(paths)
    for month in range(years * 12):
        value += invested
        earned = value * fund_returns[:, month]
        from_government = value * government_returns[:, month]
        cost = value * fund.management_cost / 12
        value += earned - cost
        result_government += from_government - cost * government_share
        result_other += earned - from_government - cost * (1 - government_share)
        if month % 12 == 11:
            year_tax = fund.tax_rate * result_other + government_rate * result_government
            value -= year_tax
            tax_paid += year_tax
            gross[:, month // 12] = value
            tax[:, month // 12] = tax_paid
            result_government[:] = 0.0
            result_other[:] = 0.0
    years_of_membership = np.arange(1, years + 1)
    deducted = contribution * years_of_membership
    # The tax falls on the deducted contributions, but never on more than the fund is worth.
    net = gross - fund.benefit_tax(years_of_membership) * np.minimum(gross, deducted)
    return {"gross": gross, "net": net, "tax": tax}


def etf_plan(returns: np.ndarray, ter: float, etf: Etf) -> dict[str, np.ndarray]:
    """Year-end values of an ETF plan of 1 euro a year, before and after the tax on the gains,
    and the stamp duty paid so far."""
    paths, months = returns.shape
    years = months // 12
    value, duty_paid = np.zeros(paths), np.zeros(paths)
    gross, duty = np.empty((paths, years)), np.empty((paths, years))
    for month in range(years * 12):
        value = (value + 1 / 12) * (1 + returns[:, month] - ter / 12)
        if month % 12 == 11:
            stamp = etf.stamp_duty * value
            value -= stamp
            duty_paid += stamp
            gross[:, month // 12] = value
            duty[:, month // 12] = duty_paid
    paid = np.arange(1, years + 1)
    # The stamp duty lowers the value but not the taxable gain: it is not a deductible cost.
    net = gross - etf.gains_tax * np.maximum(gross + duty - paid, 0.0)
    return {"gross": gross, "net": net, "duty": duty}


def price_level(inflation: np.ndarray) -> np.ndarray:
    """Year-end price level of every path (1 at the start)."""
    paths, months = inflation.shape
    # A copy, so that the monthly array behind the view can be freed.
    return np.cumprod(1 + inflation, axis=1)[:, 11::12][:, : months // 12].copy()


@dataclass
class Result:
    parameters: Parameters
    flows: list[contributions.Flows]
    fund: dict[str, np.ndarray]
    etf_per_euro: dict[str, dict[str, np.ndarray]]
    prices: np.ndarray
    worker_peak_memory: float = 0.0  # bytes, of the largest process that drew a batch

    @property
    def years(self) -> np.ndarray:
        return np.arange(1, self.prices.shape[1] + 1)

    def etf(self, name: str, measure: str, flows: contributions.Flows) -> np.ndarray:
        return flows.etf * self.etf_per_euro[name][measure]


# The year-end arrays of a batch: the fund (with the yearly tax paid so far), the ETFs per euro
# (with the stamp duty paid so far), and the price level.
FUND_ARRAYS = (*MEASURES, "tax")
ETF_ARRAYS = (*MEASURES, "duty")
KEYS = (*(f"fund_{item}" for item in FUND_ARRAYS),
        *(f"{name}_{item}" for name in ETFS for item in ETF_ARRAYS), "prices")


def _folders(base: Path, path: str) -> list[Path]:
    """The cgroup folder of `path` under `base`, and every ancestor up to `base`."""
    folder = base.joinpath(*[part for part in path.split("/") if part])
    return [folder, *[parent for parent in folder.parents if base in (parent, *parent.parents)]]


def _quota(text: str, period: str | None = None) -> float | None:
    """Cores allowed by a cgroup v2 `cpu.max` ("quota period" or "max period"), or by a cgroup
    v1 quota and period in microseconds (-1: no quota)."""
    quota, period = (text.split() if period is None else (text.strip(), period.strip()))
    if quota in ("max", "-1"):
        return None
    return int(quota) / int(period)


def cgroup_cpu_limit(cgroup: str, root: Path = Path("/sys/fs/cgroup")) -> float | None:
    """The tightest CPU quota, in cores, of this process's cgroup and of its ancestors, for
    cgroup v2 and v1; `cgroup` is the text of /proc/self/cgroup. None without a quota."""
    limits = []
    for line in cgroup.splitlines():
        try:
            hierarchy, controllers, path = line.split(":", 2)
        except ValueError:
            continue
        if hierarchy == "0" and not controllers:  # cgroup v2
            candidates = [(folder / "cpu.max", None) for folder in _folders(root, path)]
        elif "cpu" in controllers.split(","):  # cgroup v1
            bases = {root / controllers, root / "cpu", root / "cpu,cpuacct"}
            candidates = [(folder / "cpu.cfs_quota_us", folder / "cpu.cfs_period_us")
                          for base in bases for folder in _folders(base, path)]
        else:
            continue
        for quota_file, period_file in candidates:
            try:
                period = None if period_file is None else period_file.read_text()
                limit = _quota(quota_file.read_text(), period)
            except (OSError, ValueError):
                continue
            if limit:
                limits.append(limit)
    return min(limits) if limits else None


def available_cores() -> int:
    """Cores this process may use: its CPU affinity, capped by a cgroup CPU quota (a
    container), wherever the quota is set."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    try:
        limit = cgroup_cpu_limit(Path("/proc/self/cgroup").read_text())
    except OSError:
        limit = None
    return min(cores, max(1, math.ceil(limit))) if limit else cores


def worker_context() -> multiprocessing.context.BaseContext:
    """How worker processes start: forkserver where it exists (Linux, macOS), spawn elsewhere
    (Windows). Never fork: forking a process whose numpy threads are running can deadlock."""
    methods = multiprocessing.get_all_start_methods()
    return multiprocessing.get_context("forkserver" if "forkserver" in methods else "spawn")


def batch_sizes(paths: int, batch: int) -> list[int]:
    """Paths of every batch: full batches, and the rest in a last smaller one."""
    sizes = [batch] * (paths // batch)
    return sizes + [paths % batch] if paths % batch else sizes


def plans(sample: dict[str, np.ndarray], parameters: Parameters,
          government_share: float) -> dict[str, np.ndarray]:
    """The year-end arrays `KEYS` of some paths."""
    fund = fund_plan(sample["fund"], sample["government"], parameters.rules.contribution,
                     parameters.fund, government_share)
    arrays = {f"fund_{item}": fund[item] for item in FUND_ARRAYS}
    for name in ETFS:
        etf = etf_plan(sample[name], parameters.etf.ter[name], parameters.etf)
        arrays.update({f"{name}_{item}": etf[item] for item in ETF_ARRAYS})
    arrays["prices"] = price_level(sample["inflation"])
    return arrays


def peak_memory() -> float:
    """Peak resident memory of this process in bytes, or 0 where it is not available (Windows).
    Linux reports kilobytes, macOS bytes."""
    try:
        import resource
    except ImportError:
        return 0.0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak) if sys.platform == "darwin" else peak * 1024.0


def process_exists(pid: int) -> bool:
    """Whether a process is alive (POSIX only: signal 0 checks without sending anything)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # alive, but owned by another user
    return True


def watch_main_process(main: int, interval: float = 1.0) -> None:
    """Worker initializer: end the worker once the main process is gone, for example killed
    for lack of memory, instead of leaving it alive as an orphan. With forkserver a worker's
    parent is the fork server, not the main process, so the main process is watched by its
    PID. Only on POSIX systems: on Windows os.kill would terminate the process it is given."""
    if os.name != "posix":
        return

    def watch() -> None:
        while process_exists(main):
            time.sleep(interval)
        os._exit(1)

    threading.Thread(target=watch, name="watch-main-process", daemon=True).start()


def simulate_batch(columns: dict[str, np.ndarray], parameters: Parameters,
                   government_share: float, paths: int,
                   seed: np.random.SeedSequence) -> tuple[dict[str, np.ndarray], float]:
    """One batch of paths, with its own random stream, and the peak memory of the process that
    ran it. A module-level function, so that worker processes can run it."""
    sample = bootstrap(columns, paths, parameters.years * 12, parameters.block_months,
                       np.random.default_rng(seed))
    arrays = plans(sample, parameters, government_share)
    del sample
    return arrays, peak_memory()


def simulate(history: pd.DataFrame, parameters: Parameters, government_share: float,
             workers: int = 1) -> tuple[dict[str, np.ndarray], float]:
    """The year-end arrays of all paths, drawn in batches on `workers` processes, and the
    largest peak memory of a process that drew a batch."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    sizes = batch_sizes(parameters.paths, parameters.batch_paths)
    seeds = np.random.SeedSequence(parameters.seed).spawn(len(sizes))
    starts = np.cumsum([0, *sizes[:-1]])
    columns = {name: history[name].to_numpy() for name in history.columns}
    arrays = {key: np.empty((parameters.paths, parameters.years)) for key in KEYS}
    tasks = [(columns, parameters, government_share, size, seed)
             for size, seed in zip(sizes, seeds, strict=True)]
    if workers == 1 or len(sizes) == 1:
        batches = (simulate_batch(*task) for task in tasks)
        peak = _store(arrays, starts, batches)
    else:
        # map yields the batches in order and drops each one once it is stored.
        with ProcessPoolExecutor(max_workers=min(workers, len(sizes)),
                                 mp_context=worker_context(),
                                 initializer=watch_main_process,
                                 initargs=(os.getpid(),)) as pool:
            peak = _store(arrays, starts, pool.map(simulate_batch, *zip(*tasks, strict=True)))
    return arrays, peak


def _store(arrays: dict[str, np.ndarray], starts: np.ndarray, batches) -> float:
    """Copy every batch into its rows; return the largest peak memory reported."""
    peak = 0.0
    for start, (batch, batch_peak) in zip(starts, batches, strict=True):
        for key in KEYS:
            arrays[key][start:start + len(batch[key])] = batch[key]
        peak = max(peak, batch_peak)
    return peak


def run(history: pd.DataFrame, parameters: Parameters, government_share: float, *,
        deterministic: bool = False, workers: int = 1) -> Result:
    if deterministic:
        arrays = plans(constant(history, parameters.years * 12), parameters, government_share)
        worker_peak = 0.0
    else:
        arrays, worker_peak = simulate(history, parameters, government_share, workers)
    return Result(
        worker_peak_memory=worker_peak,
        parameters=parameters,
        flows=[contributions.flows(ral, parameters.rules) for ral in parameters.ral],
        fund={item: arrays[f"fund_{item}"] for item in FUND_ARRAYS},
        etf_per_euro={name: {item: arrays[f"{name}_{item}"] for item in ETF_ARRAYS}
                      for name in ETFS},
        prices=arrays["prices"],
    )


# --- summaries ----------------------------------------------------------------------------------


def plan_percentiles(result: Result, percentiles, measures: tuple[str, ...] = MEASURES,
                     terms: tuple[str, ...] = ("nominal", "real")
                     ) -> dict[tuple[str, str, str], np.ndarray]:
    """Percentiles (one row per percentile, one column per year) of the fund and of each ETF
    for 1 euro a year, by measure and terms. An ETF's percentiles for a RAL are these times its
    yearly contribution, since a positive factor keeps the order of the paths."""
    quantiles = {}
    for measure in measures:
        plan_values = {"fund": result.fund[measure]}
        plan_values.update({f"etf_{name}": result.etf_per_euro[name][measure] for name in ETFS})
        for plan, values in plan_values.items():
            if "nominal" in terms:
                quantiles[plan, measure, "nominal"] = np.percentile(values, percentiles, axis=0)
            if "real" in terms:
                quantiles[plan, measure, "real"] = np.percentile(values / result.prices,
                                                                 percentiles, axis=0)
    return quantiles


def percentile_table(result: Result) -> pd.DataFrame:
    """Percentiles of every plan, RAL, measure and year, in nominal and real terms."""
    columns = [f"p{p}" for p in result.parameters.percentiles]
    quantiles = plan_percentiles(result, result.parameters.percentiles)
    plan_names = ("fund", *(f"etf_{name}" for name in ETFS))
    rows = []
    for flows in result.flows:
        for measure in MEASURES:
            for plan in plan_names:
                scale = 1.0 if plan == "fund" else flows.etf
                for terms in ("nominal", "real"):
                    values = scale * quantiles[plan, measure, terms]
                    for year, row in zip(result.years, values.T, strict=True):
                        rows.append([flows.ral, plan, measure, terms, year, *row])
    return pd.DataFrame(rows, columns=["ral", "plan", "measure", "terms", "year", *columns])


def lead_table(result: Result) -> pd.DataFrame:
    """Share of the paths in which the fund is worth more than each ETF, year by year. The
    comparison is the same in real terms, since both divide by the same prices."""
    rows = []
    for flows in result.flows:
        for name in ETFS:
            for measure in MEASURES:
                ahead = (result.fund[measure] > result.etf(name, measure, flows)).mean(axis=0)
                rows += [[flows.ral, name, measure, year, share]
                         for year, share in zip(result.years, ahead, strict=True)]
    return pd.DataFrame(rows, columns=["ral", "etf", "measure", "year", "fund_ahead"])


def overtaking_years(fund: np.ndarray, etf: np.ndarray) -> np.ndarray:
    """For every path, the first year from which the ETF stays ahead of the fund to the end of
    the horizon, or 0 when the fund is still ahead in the last year."""
    behind = etf > fund
    stays = np.flip(np.logical_and.accumulate(np.flip(behind, axis=1), axis=1), axis=1)
    first = stays.argmax(axis=1) + 1
    return np.where(stays[:, -1], first, 0)


def overtaking_table(result: Result) -> pd.DataFrame:
    """Distribution of the year in which each ETF overtakes the fund for good (0: never)."""
    rows = []
    for flows in result.flows:
        for name in ETFS:
            for measure in MEASURES:
                years = overtaking_years(result.fund[measure], result.etf(name, measure, flows))
                values, counts = np.unique(years, return_counts=True)
                rows += [[flows.ral, name, measure, int(year), count / len(years)]
                         for year, count in zip(values, counts, strict=True)]
    return pd.DataFrame(rows, columns=["ral", "etf", "measure", "year", "share"])


def flows_table(result: Result) -> pd.DataFrame:
    return pd.DataFrame([{
        "ral": f.ral, "taxable": f.taxable, "marginal_rate": f.marginal_rate,
        "employer": f.employer, "worker": f.worker, "tax_saving": f.saving, "fund": f.fund,
        "etf": f.etf} for f in result.flows])


def who_pays(result: Result, flows: contributions.Flows, name: str = "world",
             year: int | None = None) -> dict[str, dict[str, float]]:
    """Where the mean net value after `year` years (the last by default) comes from, for the
    fund and for an ETF, in euros. The parts add up exactly, since means add up: the worker's
    net cost, the income tax saved (the State) and the employer's contribution; the market gains
    net of costs; minus the yearly tax or stamp duty paid and the tax due when paid out."""
    column = (year or len(result.years)) - 1
    years = column + 1
    fund_gross = result.fund["gross"][:, column].mean()
    fund_tax = result.fund["tax"][:, column].mean()
    fund_net = result.fund["net"][:, column].mean()
    paid_in = flows.fund * years
    fund = {"you": flows.etf * years, "state": flows.saving * years,
            "employer": flows.employer * years, "gains": fund_gross + fund_tax - paid_in,
            "yearly_tax": -fund_tax, "exit_tax": fund_net - fund_gross, "net": fund_net}
    per_euro = result.etf_per_euro[name]
    etf_gross = flows.etf * per_euro["gross"][:, column].mean()
    etf_duty = flows.etf * per_euro["duty"][:, column].mean()
    etf_net = flows.etf * per_euro["net"][:, column].mean()
    etf = {"you": flows.etf * years, "state": 0.0, "employer": 0.0,
           "gains": etf_gross + etf_duty - flows.etf * years, "yearly_tax": -etf_duty,
           "exit_tax": etf_net - etf_gross, "net": etf_net}
    return {"fund": fund, name: etf}


def summary(result: Result, measure: str = "net", horizons: tuple[int, ...] = (10, 20, 30),
            ) -> pd.DataFrame:
    """Median values in thousands of euros (nominal) and the probability that the fund leads,
    for every RAL, at a few horizons."""
    rows = []
    for flows in result.flows:
        row: dict[str, float] = {"ral": flows.ral, "etf_per_year": flows.etf}
        for year in horizons:
            if year > len(result.years):
                continue
            column = year - 1
            row[f"fund_{year}y"] = np.median(result.fund[measure][:, column]) / 1000
            for name in ETFS:
                etf = result.etf(name, measure, flows)
                row[f"{name}_{year}y"] = np.median(etf[:, column]) / 1000
                row[f"P(fund>{name})_{year}y"] = (result.fund[measure][:, column]
                                                  > etf[:, column]).mean()
        rows.append(row)
    return pd.DataFrame(rows)

"""Charts of a simulation, of the monthly history and of the sensitivity runs.

Every chart has a bold title, the settings of the run and the data sources at the bottom, and the
same colours: Fon.Te. Dinamico dark, the ETF on MSCI World green, on MSCI ACWI orange. Matplotlib
only, with its built-in `seaborn-v0_8-whitegrid` style; the Agg backend needs no display.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from pension_vs_etf import output, simulation

COLORS = {"fund": "#2c3e50", "world": "#27ae60", "acwi": "#e67e22", "inflation": "#95a5a6"}
LABELS = {"fund": "Fon.Te. Dinamico", "world": "ETF MSCI World", "acwi": "ETF MSCI ACWI",
          "inflation": "Euro area prices"}
PARTS = {  # the parts of `simulation.who_pays`, with their labels and colours
    "you": ("Your net cost", "#34495e"),
    "state": ("Income tax saved (the State)", "#2980b9"),
    "employer": ("Employer's contribution", "#8e44ad"),
    "gains": ("Market gains net of costs", "#27ae60"),
    "yearly_tax": ("Yearly tax or stamp duty", "#e67e22"),
    "exit_tax": ("Tax when paid out", "#c0392b"),
}
SOURCES = ("Data: MSCI, ECB, Deutsche Bundesbank, Banca d'Italia, Federal Reserve Board, "
           "Eurostat.")
STYLE = "seaborn-v0_8-whitegrid"
PERCENTILES = (5, 10, 25, 50, 75, 90, 95)  # of the net values in euros of today


def net_real_percentiles(result: simulation.Result) -> dict[str, np.ndarray]:
    """The `PERCENTILES` of every plan for 1 euro a year (the fund: for its contribution), net
    if paid out and in euros of today: one row per percentile, one column per year."""
    quantiles = simulation.plan_percentiles(result, PERCENTILES, measures=("net",),
                                            terms=("real",))
    return {plan: values for (plan, _, _), values in quantiles.items()}


def _rows(quantiles: dict[str, np.ndarray], plan: str, wanted: tuple[int, ...]) -> np.ndarray:
    return quantiles[plan][[PERCENTILES.index(p) for p in wanted]]


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(figure, path: Path, title: str, subtitle: str) -> Path:
    plt = _pyplot()
    figure.suptitle(title, fontweight="bold", fontsize=13)
    # About 15 characters an inch at 8 points: the note never makes the figure wider.
    width = max(40, int(figure.get_figwidth() * 15))
    note = "\n".join([*textwrap.wrap(subtitle, width), *textwrap.wrap(SOURCES, width)])
    figure.text(0.01, -0.01, note, ha="left", va="top", fontsize=8, color="dimgray")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return path


def _ral(value: float) -> str:
    return f"{value / 1000:.0f}k"


def horizons(years: int) -> list[int]:
    """Every fifth year, and the last one."""
    marks = list(range(5, years + 1, 5))
    return marks if marks and marks[-1] == years else [*marks, years]


def costs_text(parameters: simulation.Parameters) -> str:
    """The yearly costs of the plans, for the note of a chart."""
    etf, fund = parameters.etf, parameters.fund
    ters = {name: f"{output.percent(ter)}%" for name, ter in etf.ter.items()}
    same = len(set(ters.values())) == 1
    ter = (f"ETFs {next(iter(ters.values()))}" if same
           else ", ".join(f"{LABELS[name]} {value}" for name, value in ters.items()))
    fee = f" and {output.format_number(fund.membership_fee)} euros" if fund.membership_fee else ""
    return (f"Yearly costs: {ter}, plus a stamp duty of {output.percent(etf.stamp_duty)}%; fund "
            f"{output.percent(fund.management_cost)}%{fee}.")


def subtitle(result: simulation.Result, variant: str, history: tuple[str, str],
             deterministic: bool = False) -> str:
    p = result.parameters
    drawn = (f"One path of {p.years} years at the average return of every series of "
             f"{history[0]}..{history[1]}; variant {variant}." if deterministic
             else f"{p.paths:,} paths of {p.years} years in blocks of {p.block_months} months "
                  f"drawn from {history[0]}..{history[1]}; variant {variant}; seed {p.seed}.")
    return (f"{drawn} {costs_text(p)} Fund: the new composition of Fon.Te. Dinamico (call for "
            "managers of July 2025). A simulation on the past, not a forecast.")


def share_text(value: float) -> str:
    """A percentage of paths with one decimal, which shows 0 or 100 only when it is exactly so."""
    if value >= 100:
        return "100"
    if value <= 0:
        return "0"
    if value > 99.9:
        return ">99.9"
    if value < 0.1:
        return "<0.1"
    return f"{value:.1f}"


# --- charts of a simulation ---------------------------------------------------------------------


def _matrix(axis, values: np.ndarray, rows: list[str], columns: list[str]):
    image = axis.imshow(values, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    for (row, column), value in np.ndenumerate(values):
        axis.text(column, row, share_text(value), ha="center", va="center", fontsize=9,
                  fontweight="bold",
                  color="white" if value < 20 or value > 90 else "black")
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(rows)), rows)
    axis.grid(False)
    return image


def decision_matrix(result: simulation.Result, lead: pd.DataFrame, path: Path, text: str,
                    panels: list[tuple[str, str, str]], title: str) -> Path:
    """Share of the paths in which the fund is ahead, by RAL and horizon: one panel per
    (ETF, measure, panel title)."""
    plt = _pyplot()
    marks = horizons(len(result.years))
    rals = [flows.ral for flows in result.flows]
    with plt.style.context(STYLE):
        figure, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels) + 1.5,
                                                             0.5 * len(rals) + 2.4),
                                    layout="constrained", squeeze=False)
        for axis, (name, measure, panel_title) in zip(axes[0], panels, strict=True):
            table = lead[(lead.etf == name) & (lead.measure == measure)].pivot(
                index="ral", columns="year", values="fund_ahead")
            image = _matrix(axis, 100 * table.loc[rals, marks].to_numpy(),
                            [_ral(ral) for ral in rals], [f"{year}y" for year in marks])
            axis.set_title(panel_title, fontsize=11)
            axis.set_xlabel("years of saving")
            axis.set_ylabel("gross salary (RAL)")
        bar = figure.colorbar(image, ax=axes[0].tolist(), shrink=0.85)
        bar.set_label("paths in which Fon.Te. is ahead (%)")
        return _save(figure, path, title, text)


def final_values(result: simulation.Result, path: Path, text: str,
                 quantiles: dict[str, np.ndarray] | None = None) -> Path:
    """The value after the last year, net if paid out and in euros of today, for every RAL:
    median (circle), mean (diamond), 25-75% (thick bar) and 5-95% (thin bar)."""
    plt = _pyplot()
    quantiles = quantiles or net_real_percentiles(result)
    means = {"fund": (result.fund["net"][:, -1] / result.prices[:, -1]).mean()}
    for name in simulation.ETFS:
        means[f"etf_{name}"] = (result.etf_per_euro[name]["net"][:, -1]
                                / result.prices[:, -1]).mean()
    plans = {"fund": "fund", "etf_world": "world", "etf_acwi": "acwi"}
    with plt.style.context(STYLE):
        figure, axis = plt.subplots(figsize=(13, 5.5), layout="constrained")
        for index, flows in enumerate(result.flows):
            for offset, (plan, color_key) in zip((-0.25, 0.0, 0.25), plans.items(), strict=True):
                scale = (1.0 if plan == "fund" else flows.etf) / 1000
                p5, p25, p50, p75, p95 = _rows(quantiles, plan, (5, 25, 50, 75, 95))[:, -1] * scale
                x = index + offset
                color = COLORS[color_key]
                axis.plot([x, x], [p5, p95], color=color, linewidth=1.5)
                axis.plot([x, x], [p25, p75], color=color, linewidth=7, alpha=0.35,
                          solid_capstyle="butt")
                axis.plot(x, p50, "o", color=color, markersize=8,
                          label=LABELS[color_key] if index == 0 else None)
                axis.plot(x, means[plan] * scale, "D", color=color, markersize=6,
                          markeredgecolor="white")
        axis.set_xticks(range(len(result.flows)),
                        [f"RAL {_ral(f.ral)}\nETF {f.etf:,.0f}/yr" for f in result.flows])
        axis.set_ylabel("thousands of euros of today, net if paid out")
        axis.legend(title="circle: median, diamond: mean; bars: 25-75% and 5-95%", fontsize=9)
        title = f"Value after {len(result.years)} years, by gross salary"
        return _save(figure, path, title, text)


def advantage_over_time(result: simulation.Result, path: Path, text: str,
                        name: str = "world") -> Path:
    """For every RAL, the fund's net value divided by the ETF's, year by year: above 1 the fund
    is ahead. Median and the 25-75% and 10-90% bands."""
    plt = _pyplot()
    ratio = result.fund["net"] / result.etf_per_euro[name]["net"]
    quantiles = np.percentile(ratio, [10, 25, 50, 75, 90], axis=0)  # per euro of ETF
    years = result.years
    columns = 4
    rows = -(-len(result.flows) // columns)
    with plt.style.context(STYLE):
        figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows),
                                    sharex=True, sharey=True, squeeze=False,
                                    layout="constrained")
        for axis, flows in zip(axes.flat, result.flows, strict=False):
            p10, p25, p50, p75, p90 = quantiles / flows.etf
            axis.fill_between(years, p10, p90, color=COLORS["fund"], alpha=0.12,
                              label="10-90%")
            axis.fill_between(years, p25, p75, color=COLORS["fund"], alpha=0.25,
                              label="25-75%")
            axis.plot(years, p50, color=COLORS["fund"], label="median")
            axis.axhline(1, color=COLORS[name], linestyle="--", linewidth=1)
            axis.set_title(f"RAL {_ral(flows.ral)}: ETF {flows.etf:,.0f} a year", fontsize=10)
        for axis in axes.flat[len(result.flows):]:
            axis.set_visible(False)
        axes.flat[0].legend(fontsize=8)
        figure.supylabel(f"Fon.Te. / {LABELS[name]} (net if paid out; above 1: Fon.Te. ahead)")
        figure.supxlabel("years of saving")
        return _save(figure, path, f"How far ahead is the fund? Fon.Te. against {LABELS[name]}",
                     text)


def overtaking(result: simulation.Result, table: pd.DataFrame, path: Path, text: str) -> Path:
    """Left: share of the paths in which the ETF on MSCI World has overtaken the fund for good,
    by year. Right: share in which no ETF overtakes it within the horizon."""
    plt = _pyplot()
    net = table[table.measure == "net"]
    years = result.years
    rals = [flows.ral for flows in result.flows]
    with plt.style.context(STYLE):
        figure, (left, right) = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(rals)))
        for ral, color in zip(rals, colors, strict=True):
            rows = net[(net.etf == "world") & (net.ral == ral) & (net.year > 0)]
            shares = rows.set_index("year")["share"].reindex(years, fill_value=0.0).cumsum()
            left.plot(years, 100 * shares, color=color, label=f"RAL {_ral(ral)}")
        left.set_title("ETF MSCI World ahead for good, from the year shown", fontsize=11)
        left.set_xlabel("year from which the ETF stays ahead")
        left.set_ylabel("share of the paths (%, cumulative)")
        left.legend(fontsize=8)
        width = 0.38
        for offset, name in ((-width / 2, "world"), (width / 2, "acwi")):
            never = [net[(net.etf == name) & (net.ral == ral) & (net.year == 0)]["share"].sum()
                     for ral in rals]
            shares = 100 * np.array(never)
            bars = right.bar(np.arange(len(rals)) + offset, shares, width, color=COLORS[name],
                             label=LABELS[name])
            right.bar_label(bars, [share_text(share) for share in shares], fontsize=7)
        right.set_xticks(range(len(rals)), [_ral(ral) for ral in rals])
        right.set_ylim(0, 105)
        right.set_title(f"Fon.Te. still ahead after {len(years)} years", fontsize=11)
        right.set_xlabel("gross salary (RAL)")
        right.set_ylabel("share of the paths (%)")
        right.legend(fontsize=8)
        return _save(figure, path, "When does the ETF overtake the fund? (net if paid out)", text)


def _pick(values: list[float], wanted: tuple[float, ...]) -> list[float]:
    chosen = [value for value in wanted if value in values]
    if chosen:
        return chosen
    return sorted({values[0], values[len(values) // 2], values[-1]})


def who_pays(result: simulation.Result, path: Path, text: str,
             rals: tuple[float, ...] = (30_000.0, 60_000.0, 150_000.0)) -> Path:
    """Where the mean net value after the last year comes from, for the fund and the ETF on
    MSCI World, at three RALs: contributions by who pays them, market gains, and taxes."""
    plt = _pyplot()
    flows_by_ral = {flows.ral: flows for flows in result.flows}
    chosen = _pick(list(flows_by_ral), rals)
    with plt.style.context(STYLE):
        figure, axes = plt.subplots(1, len(chosen), figsize=(5 * len(chosen), 5.5), sharey=True,
                                    layout="constrained", squeeze=False)
        for axis, ral in zip(axes[0], chosen, strict=True):
            parts = simulation.who_pays(result, flows_by_ral[ral])
            for x, values in enumerate(parts.values()):
                up = down = 0.0
                for part, (label, color) in PARTS.items():
                    value = values[part] / 1000
                    if value >= 0:
                        axis.bar(x, value, 0.6, bottom=up, color=color,
                                 label=label if x == 0 and ral == chosen[0] else None)
                        up += value
                    else:
                        axis.bar(x, value, 0.6, bottom=down, color=color, hatch="//",
                                 label=label if x == 0 and ral == chosen[0] else None)
                        down += value
                net = values["net"] / 1000
                axis.plot(x, net, "D", color="black", markersize=8)
                axis.annotate(f"net {net:,.0f}k", (x, net), xytext=(10, 0),
                              textcoords="offset points", va="center", fontsize=9,
                              fontweight="bold")
            axis.axhline(0, color="black", linewidth=0.8)
            axis.set_xticks([0, 1], [LABELS["fund"], LABELS["world"]])
            axis.set_title(f"RAL {_ral(ral)}", fontsize=11)
        axes[0][0].set_ylabel("thousands of euros (mean of the paths, nominal)")
        figure.legend(loc="outside right center", fontsize=9)
        return _save(figure, path, f"Who pays for the savings after {len(result.years)} years?",
                     text)


def risk_return(result: simulation.Result, path: Path, text: str,
                quantiles: dict[str, np.ndarray] | None = None) -> Path:
    """After the last year, net if paid out and in euros of today: the median against the worst
    5% (P5). One point for the fund, one per RAL for each ETF."""
    plt = _pyplot()
    quantiles = quantiles or net_real_percentiles(result)
    with plt.style.context(STYLE):
        figure, axis = plt.subplots(figsize=(9, 7), layout="constrained")
        p5, p50 = _rows(quantiles, "fund", (5, 50))[:, -1] / 1000
        axis.scatter(p5, p50, s=140, color=COLORS["fund"], marker="*", label=LABELS["fund"],
                     zorder=3)
        for name, marker in (("world", "o"), ("acwi", "s")):
            low, mid = _rows(quantiles, f"etf_{name}", (5, 50))[:, -1] / 1000
            for flows in result.flows:
                axis.scatter(low * flows.etf, mid * flows.etf, color=COLORS[name], marker=marker,
                             label=LABELS[name] if flows is result.flows[0] else None)
                if name == "world":
                    axis.annotate(_ral(flows.ral), (low * flows.etf, mid * flows.etf),
                                  xytext=(7, -1), textcoords="offset points", va="center",
                                  fontsize=8)
        axis.set_xlabel("worst 5% (P5), thousands of euros of today")
        axis.set_ylabel("median, thousands of euros of today")
        axis.legend(fontsize=9)
        title = f"Return against risk after {len(result.years)} years (net if paid out)"
        return _save(figure, path, title, text)


def values_over_time(result: simulation.Result, path: Path, text: str,
                     quantiles: dict[str, np.ndarray] | None = None) -> Path:
    """For every RAL, the net value in euros of today year by year: median and 10-90%."""
    plt = _pyplot()
    quantiles = quantiles or net_real_percentiles(result)
    years = result.years
    columns = 4
    rows = -(-len(result.flows) // columns)
    with plt.style.context(STYLE):
        figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.2 * rows),
                                    sharex=True, sharey=True, squeeze=False,
                                    layout="constrained")
        for axis, flows in zip(axes.flat, result.flows, strict=False):
            for plan, key, style in (("fund", "fund", "-"), ("etf_world", "world", "-"),
                                     ("etf_acwi", "acwi", "--")):
                scale = (1.0 if plan == "fund" else flows.etf) / 1000
                low, median, high = _rows(quantiles, plan, (10, 50, 90)) * scale
                axis.plot(years, median, style, color=COLORS[key], label=LABELS[key])
                if style == "-":
                    axis.fill_between(years, low, high, color=COLORS[key], alpha=0.15)
            axis.set_title(f"RAL {_ral(flows.ral)}: ETF {flows.etf:,.0f} a year", fontsize=10)
        for axis in axes.flat[len(result.flows):]:
            axis.set_visible(False)
        axes.flat[0].legend(fontsize=8)
        figure.supylabel("thousands of euros of today, net if paid out (median, 10-90%)")
        figure.supxlabel("years of saving")
        return _save(figure, path, "Savings over time, by gross salary", text)


def lead_by_year(result: simulation.Result, lead: pd.DataFrame, path: Path, text: str) -> Path:
    """Share of the paths in which the fund is ahead of each ETF, year by year and by RAL."""
    plt = _pyplot()
    net = lead[lead.measure == "net"]
    with plt.style.context(STYLE):
        figure, axes = plt.subplots(1, len(simulation.ETFS), figsize=(13, 4.5), sharey=True,
                                    layout="constrained")
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(result.flows)))
        for axis, name in zip(axes, simulation.ETFS, strict=True):
            for flows, color in zip(result.flows, colors, strict=True):
                rows = net[(net.etf == name) & (net.ral == flows.ral)]
                axis.plot(rows["year"], 100 * rows["fund_ahead"], color=color,
                          label=f"RAL {_ral(flows.ral)}")
            axis.axhline(50, color="gray", linestyle=":", linewidth=1)
            axis.set_title(f"against {LABELS[name]}", fontsize=11)
            axis.set_xlabel("years of saving")
            axis.set_ylim(0, 101)
        axes[0].set_ylabel("paths in which Fon.Te. is ahead (%)")
        axes[-1].legend(fontsize=8, loc="lower left")
        return _save(figure, path, "Is the fund ahead? Year by year (net if paid out)", text)


def simulation_charts(result: simulation.Result, lead: pd.DataFrame, overtaking_table: pd.DataFrame,
                      folder: Path, text: str) -> list[Path]:
    """Every chart of a simulation, numbered as in the README."""
    quantiles = net_real_percentiles(result)
    return [
        decision_matrix(result, lead, folder / "01_decision_matrix.png", text,
                        [(name, "net", f"against {LABELS[name]}") for name in simulation.ETFS],
                        "Is the fund ahead? Share of the paths, net if paid out"),
        decision_matrix(result, lead, folder / "02_exit_taxes.png", text,
                        [("world", "gross", "before the taxes when paid out"),
                         ("world", "net", "after the taxes when paid out")],
                        f"Fon.Te. against {LABELS['world']}: the weight of the taxes when "
                        f"paid out"),
        final_values(result, folder / "03_final_values.png", text, quantiles),
        advantage_over_time(result, folder / "04_advantage_over_time.png", text),
        overtaking(result, overtaking_table, folder / "05_overtaking.png", text),
        who_pays(result, folder / "06_who_pays.png", text),
        risk_return(result, folder / "07_risk_return.png", text, quantiles),
        values_over_time(result, folder / "08_values_over_time.png", text, quantiles),
        lead_by_year(result, lead, folder / "09_lead_by_year.png", text),
    ]


# --- charts of the history ----------------------------------------------------------------------


def _history_label(key: str) -> str:
    return f"{LABELS['fund']} (new composition, gross)" if key == "fund" else LABELS[key]


def history_charts(table: pd.DataFrame, folder: Path) -> list[Path]:
    """The growth of 100 euros with its drawdowns, and the calendar-year returns, of the fund's
    composition (gross of the fund's tax and costs), MSCI World, MSCI ACWI and prices."""
    plt = _pyplot()
    import matplotlib.ticker

    text = (f"Monthly history {table.index[0]:%Y-%m}..{table.index[-1]:%Y-%m}; the fund's "
            f"composition is gross of its tax and costs, the indexes are net total return in "
            f"euros.")
    series = ("fund", "world", "acwi")
    start = table.index[0] - pd.offsets.MonthEnd(1)
    levels = pd.concat([pd.DataFrame(100.0, index=[start], columns=table.columns),
                        100 * (1 + table).cumprod()])
    with plt.style.context(STYLE):
        figure, (top, bottom) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True,
                                             height_ratios=[3, 1.3], layout="constrained")
        for key in (*series, "inflation"):
            top.plot(levels.index, levels[key], color=COLORS[key],
                     label=f"{_history_label(key)}: 100 -> {levels[key].iloc[-1]:,.0f}",
                     linestyle=":" if key == "inflation" else "-")
        top.set_yscale("log")
        ticks = [tick for tick in (25, 50, 60, 75, 100, 150, 200, 300, 400, 600, 800, 1000, 1500,
                                   2000) if levels.min().min() <= tick <= levels.max().max()]
        top.set_yticks(ticks, [f"{tick:,}" for tick in ticks])
        top.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        top.set_ylabel("value of 100 euros (log scale)")
        top.legend(fontsize=9)
        for key in series:
            drawdown = 100 * (levels[key] / levels[key].cummax() - 1)
            bottom.plot(drawdown.index, drawdown, color=COLORS[key], linewidth=1)
        fund = 100 * (levels["fund"] / levels["fund"].cummax() - 1)
        bottom.fill_between(fund.index, fund, 0, color=COLORS["fund"], alpha=0.15)
        bottom.set_ylabel("below the peak (%)")
        bottom.set_xlim(levels.index[0], levels.index[-1])
        growth = _save(figure, folder / "10_history_growth.png",
                       "Growth of 100 euros, and the falls from each peak", text)

    yearly = (1 + table[list(series)]).groupby(table.index.year).prod() - 1
    labels = [str(year) for year in yearly.index]
    if table.index[-1].month != 12:
        labels[-1] += f"\nto {table.index[-1]:%b}"
    with plt.style.context(STYLE):
        figure, axis = plt.subplots(figsize=(15, 5.5), layout="constrained")
        width = 0.27
        for offset, key in zip((-width, 0.0, width), series, strict=True):
            axis.bar(np.arange(len(yearly)) + offset, 100 * yearly[key], width,
                     color=COLORS[key], label=_history_label(key))
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(range(len(yearly)), labels, fontsize=8)
        axis.set_ylabel("return in the calendar year (%)")
        axis.legend(fontsize=9)
        annual = _save(figure, folder / "11_history_annual.png",
                       "Calendar-year returns: the fund's composition against the ETF indexes",
                       text)
    return [growth, annual]


# --- chart of the sensitivity runs --------------------------------------------------------------


def sensitivity(frame: pd.DataFrame, path: Path, text: str,
                rals: tuple[float, ...] = (30_000.0, 40_000.0, 60_000.0),
                title: str = "How much do the assumptions matter?") -> Path:
    """For a few RALs, the share of the paths in which the fund is ahead after the last year
    (net if paid out) in every variant: a dot for each ETF, dashed lines at the base run (the
    first variant)."""
    plt = _pyplot()
    chosen = _pick(sorted(frame["ral"].unique().tolist()), rals)
    variants = list(dict.fromkeys(frame["variant"]))
    shown = 100 * frame.loc[frame.ral.isin(chosen), "fund_ahead"]
    low = max(0.0, 5 * np.floor(shown.min() / 5) - 5)
    with plt.style.context(STYLE):
        figure, axes = plt.subplots(1, len(chosen), figsize=(4.6 * len(chosen) + 2,
                                                             0.55 * len(variants) + 2.2),
                                    sharey=True, layout="constrained", squeeze=False)
        positions = np.arange(len(variants))
        for axis, ral in zip(axes[0], chosen, strict=True):
            rows = frame[frame.ral == ral]
            for offset, name, marker in ((-0.14, "world", "o"), (0.14, "acwi", "D")):
                values = 100 * (rows[rows.etf == name].set_index("variant")["fund_ahead"]
                                .reindex(variants))
                axis.axvline(values.iloc[0], color=COLORS[name], linestyle="--", linewidth=1)
                axis.scatter(values, positions + offset, marker=marker, color=COLORS[name],
                             zorder=3, label=f"against {LABELS[name]}")
                for value, position in zip(values, positions + offset, strict=True):
                    axis.annotate(share_text(value), (value, position), xytext=(7, 0),
                                  textcoords="offset points", va="center", fontsize=8,
                                  color=COLORS[name])
            axis.set_xlim(low, 104)
            axis.set_yticks(positions, variants)
            axis.set_ylim(len(variants) - 0.5, -0.5)
            axis.set_title(f"RAL {_ral(ral)}", fontsize=11)
            axis.set_xlabel("paths in which Fon.Te. is ahead (%)")
        figure.legend(*axes[0][0].get_legend_handles_labels(), loc="outside right center",
                      fontsize=9, title="dashed: the base run")
        return _save(figure, path, f"{title} Fund ahead at the end, net if paid out", text)

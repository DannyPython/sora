"""Report figures for "Experimental Methods and Results" (SSEF 2027): M0 (classical Vasicek) vs M1 (SOFR / FX anchored).

    python plot_report_figures.py                  # reads results/ (and data/ for Fig. 1), writes figures/*.png
    python plot_report_figures.py --results results --data data --out figures

This script PLOTS; it does not estimate anything. Every number on a figure is read from a CSV written by the team's
run_*.py scripts and every read is logged to figures/trace_log.csv (figure, csv file, row / metric, value). A figure
whose CSV or metric is missing is skipped with a "SKIPPED ..." line; nothing is substituted.

Figure -> report subheading -> source
  fig1_sora_sofr_break        3.1 / 3.4   data/*.csv (raw series), m1/gate_gregory_hansen.csv
  fig2_test_battery           3.2         validation/headline.csv (+ validation_rejection.csv for the size / power reading)
  fig3_m0_gate_ar1            3.3         m0/headline.csv
  fig4_m1_calibration_nested  3.5 / 3.6   m1/headline.csv
  fig5_evt_tail_index         3.8         evt/m0_vs_m1.csv, evt/threshold_table.csv
  fig6_var_backtest_up        3.9         backtest/headline.csv
  fig7_oos_race               3.10        m1/race_summary.csv
  fig8_horizon_down_tail      3.11        horizons/breaches.csv
3.7 (break placebo) is a table in the prose and 3.12 (S-REIT transmission) is not built: neither gets a figure.
"""
from __future__ import annotations

import argparse
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# ------------------------------------------------------------------ look
C = {"RW": "#4d4d4d", "M0": "#008080", "M1": "#E8871E",                  # the three models, same colour on every figure
     "calibrated": "#008080", "over": "#E8871E", "power": "#1F3A5F", "neutral": "#9a9a9a",
     "sora": "#111111", "sofr": "#008080", "ink": "#222222", "grid": "#cfcfcf", "zone": "#fdf3e1"}
C1_CI_LEVEL = 95    # not stored in m0/headline.csv: ssef.gate.adf_gate(alpha=0.05) gives a 95% CI (report.py prints "95% bootstrap CI")
MODELS = ("rw", "m0", "m1")
MLAB = {"rw": "RW", "m0": "M0", "m1": "M1"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold", "mathtext.cal": "sans", "mathtext.sf": "sans", "mathtext.tt": "sans", "font.size": 11, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.titlepad": 10,
        "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
        "axes.facecolor": "white", "axes.edgecolor": "#cfcfcf", "axes.linewidth": 1.3,          # boxed axes, light frame
        "axes.spines.top": True, "axes.spines.right": True, "axes.grid": True,
        "grid.color": "#cfcfcf", "grid.linewidth": 1.0, "axes.axisbelow": True,
        "xtick.color": "#222222", "ytick.color": "#222222", "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": "#cfcfcf", "legend.fancybox": True,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
        "hatch.linewidth": 0.9, "text.color": C["ink"], "axes.labelcolor": C["ink"]})


# ------------------------------------------------------------------ reading CSVs, with a trace of every value used
class Missing(Exception):
    """A CSV, column or metric the figure needs is not there."""


class Source:
    def __init__(self, results: Path, data: Path):
        self.results, self.data, self.trace, self._cache = Path(results), Path(data), [], {}
        self.fig = ""

    def csv(self, rel: str, base: str = "results", **kw) -> pd.DataFrame:
        p = (self.results if base == "results" else self.data) / rel
        if not p.exists():
            raise Missing(f"{p} not found")
        if p not in self._cache:
            self._cache[p] = pd.read_csv(p, **kw)
        return self._cache[p]

    def log(self, rel: str, where: str, value) -> None:
        self.trace.append({"figure": self.fig, "csv": rel, "where": where, "value": value})

    def headline(self, folder: str) -> pd.DataFrame:
        df = self.csv(f"{folder}/headline.csv")
        if not {"section", "metric", "value"} <= set(df.columns):
            raise Missing(f"{folder}/headline.csv has no section / metric / value columns")
        return df

    def metric(self, folder: str, section: str, metric: str, numeric: bool = True):
        """One value of a headline.csv, by section and metric."""
        df = self.headline(folder)
        row = df[(df["section"] == section) & (df["metric"] == metric)]
        if row.empty:
            raise Missing(f"{folder}/headline.csv: metric {section}/{metric} absent")
        v = row["value"].iloc[0]
        v = float(v) if numeric else v
        self.log(f"{folder}/headline.csv", f"{section}/{metric}", v)
        return v

    def cell(self, rel: str, row_mask, col: str, where: str):
        df = self.csv(rel)
        if col not in df.columns:
            raise Missing(f"{rel}: column {col} absent")
        sel = df[row_mask(df)]
        if sel.empty:
            raise Missing(f"{rel}: row for {where} absent")
        v = sel[col].iloc[0]
        v = float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
        self.log(rel, f"{where}.{col}", v)
        return v


def save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fmt(v, nd: int = 1) -> str:
    """Round half up (13.25 -> 13.3), as a reader would; Python's f-string rounds half to even."""
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pfmt(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ------------------------------------------------------------------ Fig 1  SORA vs SOFR with the Gregory-Hansen break
def fig1(S: Source, out: Path):
    sora = S.csv("Domestic_Interest_Rates_clean.csv", base="data")
    sofr = S.csv("SOFR_clean.csv", base="data")
    for df, cols in ((sora, ("SORA Value Date", "SORA")), (sofr, ("SOFR Effective Date", "SOFR"))):
        if not set(cols) <= set(df.columns):
            raise Missing(f"data file lacks columns {cols}")
    gh = S.csv("m1/gate_gregory_hansen.csv")
    for c in ("model", "break_date", "p_value"):
        if c not in gh.columns:
            raise Missing(f"m1/gate_gregory_hansen.csv: column {c} absent")
    g = gh[gh["model"] == "C"]
    if g.empty:
        raise Missing("m1/gate_gregory_hansen.csv: no level-shift (model C) row")
    bd, pv = pd.Timestamp(g["break_date"].iloc[0]), float(g["p_value"].iloc[0])
    S.log("m1/gate_gregory_hansen.csv", "model=C.break_date", str(bd.date()))
    S.log("m1/gate_gregory_hansen.csv", "model=C.p_value", pv)
    x1 = pd.to_datetime(sora["SORA Value Date"], format="%d/%m/%Y")
    x2 = pd.to_datetime(sofr["SOFR Effective Date"], format="%d/%m/%Y")
    S.log("Domestic_Interest_Rates_clean.csv", "SORA (all rows)", f"{len(sora)} rows, {x1.min().date()} to {x1.max().date()}")
    S.log("SOFR_clean.csv", "SOFR (all rows)", f"{len(sofr)} rows, {x2.min().date()} to {x2.max().date()}")

    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.plot(x2, sofr["SOFR"], color=C["sofr"], lw=1.8, label="SOFR")
    ax.plot(x1, sora["SORA"], color=C["sora"], lw=1.4, label="SORA")
    ax.axvline(bd, color="#111111", lw=2.0, ls=":", label="Gregory-Hansen break")
    ax.annotate(f"Gregory-Hansen break\n{bd:%d %b %Y}, p = {pfmt(pv)}", xy=(bd, 0.50), xycoords=("data", "axes fraction"),
                xytext=(10, 0), textcoords="offset points", ha="left", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cfcfcf", lw=1.0))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set(ylabel="Rate (% per annum)", xlabel="Date", title="SORA and SOFR: where is the structural break?")
    ax.set_xlim(x1.min() - pd.Timedelta(days=20), x1.max() + pd.Timedelta(days=20))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    return save(fig, out, "fig1_sora_sofr_break")


# ------------------------------------------------------------------ Fig 2  size and power of the test battery
TESTS = [("classical_f_pct", "classical", "Classical F"), ("hac_wald_pct", "hac", "HAC Wald"),
         ("bootstrap_f_pct", "boot", "Bootstrap F"), ("engle_granger_pct", "eg", "Engle-Granger gate"),
         ("ecm_bootstrap_gate_pct", "ecm_gate", "ECM bootstrap gate"), ("cusum_pct", "cusum", "CUSUM stability")]
# Which tests have a TRUE null in a scenario (rejection rate = SIZE) and which a FALSE one (= POWER).
#  * the five tests about the SOFR link: null ("M0 is enough" / "no SOFR link") is true exactly when the truth has no link,
#    i.e. in spurious and m0_break, false in m1_*;
#  * CUSUM tests parameter STABILITY: its null is true unless the truth has a break, i.e. false only in m0_break.
# (same rule as ssef.validate_tests.null_is_true; checked against validation_rejection.csv when that file is present.)
NO_LINK = {"spurious": True, "m0_break": True}
HAS_BREAK = {"m0_break"}


def null_true(scenario: str, key: str) -> bool:
    if key == "cusum":
        return scenario not in HAS_BREAK
    return NO_LINK.get(scenario, scenario.startswith("m0"))


def fig2(S: Source, out: Path):
    h = S.headline("validation")
    secs = list(dict.fromkeys(h["section"]))
    est = [s for s in secs if re.fullmatch(r"m1_b1_a-0\.\d+", s) and not s.endswith("-0.0300")]
    if "spurious" not in secs or "m0_break" not in secs or len(est) != 1:
        raise Missing(f"validation/headline.csv: need scenarios spurious, m0_break and one m1_b1_a<estimated speed>, found {secs}")
    scenarios = ["spurious", "m0_break", est[0]]
    titles = {"spurious": "Spurious: no SOFR link", "m0_break": "Level shift only: no SOFR link",
              est[0]: r"Real SOFR link ($\beta_1$ = 1)"}
    # the pipeline's own reading of each cell (size: ok / conservative / oversized / false pass; power), if its file is there
    reading = {}
    try:
        rj = S.csv("validation/validation_rejection.csv")
        for _, r in rj.iterrows():
            reading[(r["dgp"], r["test"])] = (r["reading"], r["truth"])
    except Missing:
        print("  note: validation/validation_rejection.csv absent: size bars are drawn in neutral grey (no calibrated / over-rejecting reading)")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.0), sharex=True, sharey=True)
    y = np.arange(len(TESTS))[::-1]
    for ax, sc in zip(axes, scenarios):
        kinds = []
        for yi, (metric, key, label) in zip(y, TESTS):
            v = S.metric("validation", sc, metric)
            size = null_true(sc, key)
            kinds.append(size)
            if (sc, key) in reading:                                              # cross-check the rule against the pipeline's file
                truth = reading[(sc, key)][1]
                if size != truth.startswith("null true"):
                    print(f"  WARNING fig2: size/power rule disagrees with validation_rejection.csv for {sc}/{key} ({truth})")
            if not size:
                color, hatch = C["power"], "//"
            else:
                rd = reading.get((sc, key), ("", ""))[0]
                color, hatch = (C["over"] if rd in ("oversized", "false pass") else C["calibrated"] if rd in ("ok", "conservative")
                                else C["neutral"]), None
            ax.barh(yi, v, height=0.62, color=color, edgecolor="white", hatch=hatch, zorder=3)
            ax.text(max(v, 5.0) + 1.6, yi, f"{fmt(v)}%", va="center", fontsize=10.5)       # label clear of the 5% line
        ax.axvline(5, color="#111111", lw=1.8, ls="--", zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels([t[2] for t in TESTS])
        ax.set(xlim=(0, 112), xlabel="Simulated datasets rejecting at 5% (%)")
        ax.set_title(titles[sc], fontsize=13)
        ax.grid(axis="y", visible=False)
        mode = "SIZE: close to 5% is right" if all(kinds[:5]) else "POWER: higher is better"
        note = {"m0_break": "CUSUM null (no break) is false here: its bar is power",
                est[0]: "CUSUM null (no break) is true here: its bar is size"}.get(sc, "")
        ax.text(0.5, -0.20, mode, transform=ax.transAxes, ha="center", fontsize=11, fontweight="bold", color="#333333")
        if note:
            ax.text(0.5, -0.27, note, transform=ax.transAxes, ha="center", fontsize=9.5, color="#555555")
    axes[0].plot([], [], color="#111111", lw=1.8, ls="--", label="5% nominal level")
    axes[0].legend(loc="lower right", fontsize=10)
    fig.legend(handles=[Patch(fc=C["calibrated"], label="size: calibrated or conservative"), Patch(fc=C["over"], label="size: over-rejects"),
                        Patch(fc=C["power"], hatch="//", ec="white", label="power (null false)")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.11))
    fig.suptitle("Validation: do the tests behave on data with a known answer?", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save(fig, out, "fig2_test_battery")


# ------------------------------------------------------------------ Fig 3  M0 gate: AR(1) coefficient
def fig3(S: Source, out: Path):
    c1 = S.metric("m0", "gate", "c1_bias_corrected")
    lo, hi = S.metric("m0", "gate", "c1_ci_low"), S.metric("m0", "gate", "c1_ci_high")
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.hlines(0, lo, hi, color=C["M0"], lw=5, zorder=3)
    ax.plot([c1], [0], "o", color="#111111", ms=12, mec="white", mew=1.5, zorder=4)
    ax.axvline(1.0, color=C["M1"], lw=2.6, zorder=2)
    ax.annotate(f"bias-corrected c1 = {c1:.4f}", xy=(c1, 0), xytext=(4, 14), textcoords="offset points", ha="right", fontsize=12)
    ax.annotate(f"{lo:.4f}", xy=(lo, 0), xytext=(0, -15), textcoords="offset points", ha="center", va="top", fontsize=11)
    ax.annotate(f"{hi:.4f}", xy=(hi, 0), xytext=(0, -15), textcoords="offset points", ha="center", va="top", fontsize=11)
    ax.annotate("unit root (c1 = 1)", xy=(1.0, 0.5), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                fontsize=12, color=C["M1"], fontweight="bold")
    pad = 0.18 * (max(hi, 1.0) - lo)
    ax.set(xlim=(lo - pad, max(hi, 1.0) + pad * 2), ylim=(-0.6, 0.6), xlabel="Daily AR(1) persistence c1", title="M0 gate: is the AR(1) coefficient below 1?")
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.text(0.0, -0.27, f"Bar: {C1_CI_LEVEL}% grid-bootstrap confidence interval of the bias-corrected c1",
            transform=ax.transAxes, fontsize=10, color="#444444")
    return save(fig, out, "fig3_m0_gate_ar1")


# ------------------------------------------------------------------ Fig 4  M1 calibration without / with the break, nested bootstrap p
def fig4(S: Source, out: Path):
    vals = {(k, s): S.metric("m1", "ecm", f"{k}_{s}") for k in ("kappa_per_yr", "beta1") for s in ("no_break", "break")}
    p_nb, p_br = S.metric("m1", "m1_vs_m0", "nested_boot_p_no_break"), S.metric("m1", "m1_vs_m0", "nested_boot_p_break")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    spec = [("kappa_per_yr", r"$\kappa$", "Reversion speed (per year)"), ("beta1", r"$\beta_1$", "Long-run slope on SOFR")]
    for ax, (k, sym, ylab) in zip(axes, spec):
        v = [vals[(k, "no_break")], vals[(k, "break")]]
        b = ax.bar([0, 1], v, width=0.58, color=["#7fbfbf", C["M0"]], zorder=3)
        for xi, vi in zip((0, 1), v):
            ax.annotate(fmt(vi, 2), xy=(xi, vi), xytext=(0, 4 if vi >= 0 else -11), textcoords="offset points", ha="center", fontsize=12, fontweight="bold")
        ax.axhline(0, color="#444444", lw=1.0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No break", "With break"])
        ax.set(ylabel=ylab)
        ax.set_title(sym, fontsize=15, pad=4)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
    fig.suptitle("M1 calibration: without vs with the structural break", fontsize=16, fontweight="bold", y=1.02)
    fig.text(0.5, 0.945, f"Nested bootstrap F-test, H0: M0 suffices.   No break: p = {pfmt(p_nb)}.   With break: p = {pfmt(p_br)}.",
             ha="center", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return save(fig, out, "fig4_m1_calibration_nested")


# ------------------------------------------------------------------ Fig 5  EVT: GPD tail index, M0 -> M1
def fig5(S: Source, out: Path):
    cmp_ = S.csv("evt/m0_vs_m1.csv")
    need = {"tail", "q", "xi_M0", "xi_M1", "d_xi", "d_xi_lo", "d_xi_hi", "level"}
    if not need <= set(cmp_.columns):
        raise Missing(f"evt/m0_vs_m1.csv: columns {sorted(need - set(cmp_.columns))} absent")
    tt = S.csv("evt/threshold_table.csv")
    if not {"model", "tail", "q", "xi"} <= set(tt.columns):
        raise Missing("evt/threshold_table.csv: needs model, tail, q, xi")
    names = {"up": "Upper tail (rate rises)", "down": "Lower tail (rate falls)"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    for ax, tail in zip(axes, ("up", "down")):
        c = cmp_[cmp_["tail"] == tail]
        if c.empty:
            raise Missing(f"evt/m0_vs_m1.csv: tail {tail} absent")
        c = c.iloc[0]
        for col in ("q", "xi_M0", "xi_M1", "d_xi", "d_xi_lo", "d_xi_hi", "level"):
            S.log("evt/m0_vs_m1.csv", f"tail={tail}.{col}", float(c[col]))
        g = tt[tt["tail"] == tail]
        qs = sorted(g["q"].unique())
        for i, q in enumerate(qs):
            m0 = g[(g["model"] == "M0") & np.isclose(g["q"], q)]["xi"].iloc[0]
            m1 = g[(g["model"] == "M1") & np.isclose(g["q"], q)]["xi"].iloc[0]
            S.log("evt/threshold_table.csv", f"tail={tail},q={q}.xi_M0/xi_M1", f"{m0:.6g} / {m1:.6g}")
            main = np.isclose(q, c["q"])
            dx = 0.07                                                          # M0 left, M1 right: both stay visible when xi is almost equal
            ax.plot([i - dx, i + dx], [m0, m1], color="#555555" if main else "#bdbdbd", lw=3 if main else 1.8, zorder=2)
            ax.scatter([i - dx], [m0], s=130 if main else 70, color=C["M0"], zorder=3, edgecolor="white", lw=0.8)
            ax.scatter([i + dx], [m1], s=130 if main else 70, color=C["M1"], zorder=3, edgecolor="white", lw=0.8)
            if main:
                ax.annotate(f"{m0:.3f}", xy=(i - dx, m0), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", fontsize=11, color=C["M0"], fontweight="bold")
                ax.annotate(f"{m1:.3f}", xy=(i + dx, m1), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=11, color=C["M1"], fontweight="bold")
        ax.axhline(0, color="#444444", lw=0.8, ls=":")
        ax.set_xticks(range(len(qs)))
        ax.set_xticklabels([f"{q:.3g}" for q in qs])
        ax.set(xlabel="Threshold quantile q", ylim=None)
        lvl = c["level"] * 100
        ax.set_title(names[tail], pad=30)
        ax.text(0.5, 1.035, rf"$\Delta\xi$ = {c['d_xi']:+.3f},  {lvl:.0f}% CI [{c['d_xi_lo']:+.3f}, {c['d_xi_hi']:+.3f}]  (q = {c['q']:.2f})",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=12)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(r"GPD tail index $\xi$")
    axes[0].legend(handles=[plt.Line2D([], [], marker="o", color="none", mfc=C["M0"], mec="white", ms=11, label="M0"),
                            plt.Line2D([], [], marker="o", color="none", mfc=C["M1"], mec="white", ms=11, label="M1")],
                   loc="upper left")
    fig.suptitle("Extreme tails: is M1's tail index different from M0's?", fontsize=16, fontweight="bold", y=1.03)
    fig.tight_layout()
    return save(fig, out, "fig5_evt_tail_index")


# ------------------------------------------------------------------ Fig 6  VaR backtest, up tail: breaches vs expected
def fig6(S: Source, out: Path):
    h = S.headline("backtest")
    pat = re.compile(r"^up (\d+)% (\w+)\s+(rw|m0|m1)$")
    rows = {}
    for sec, met, val in zip(h["section"], h["metric"], h["value"]):
        m = pat.match(met)
        if sec == "var_h1" and m:
            k = re.match(r"^\s*(\d+)\s*/\s*([\d.]+)", str(val))
            if not k:
                raise Missing(f"backtest/headline.csv: cannot read breaches / expected from '{val}' ({met})")
            rows[(int(m.group(1)), m.group(2), m.group(3))] = (int(k.group(1)), float(k.group(2)))
            S.log("backtest/headline.csv", f"{sec}/{met}", str(val))
    levels = sorted({k[0] for k in rows}, reverse=True)
    methods = [m for m in ("normal", "evt", "garch", "cevt") if any(k[1] == m for k in rows)]
    if not rows:
        raise Missing("backtest/headline.csv: no 'up <level>% <method> <model>' rows in section var_h1")
    label = {"normal": "Gaussian", "evt": "EVT (GPD)", "garch": "GARCH-t", "cevt": "Conditional EVT"}
    fig, axes = plt.subplots(1, len(levels), figsize=(7.2 * len(levels), 5.6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, lev in zip(axes, levels):
        exp = {rows[(lev, m, "rw")][1] for m in methods if (lev, m, "rw") in rows}
        w = 0.25
        for j, mod in enumerate(MODELS):
            xs = np.arange(len(methods)) + (j - 1) * w
            ys = [rows.get((lev, m, mod), (np.nan, np.nan))[0] for m in methods]
            ax.bar(xs, ys, width=w * 0.92, color=C[MLAB[mod]], label=MLAB[mod], zorder=3)
            for x, yv in zip(xs, ys):
                if not np.isfinite(yv):
                    continue
                near = any(abs(yv - e) < 0.07 * max(exp) for e in exp)                # label would sit on the dashed line
                if near:
                    ax.annotate(f"{int(yv)}", xy=(x, yv), xytext=(0, -4), textcoords="offset points", ha="center", va="top", fontsize=10.5,
                                fontweight="bold", color="white", zorder=6)
                else:
                    ax.annotate(f"{int(yv)}", xy=(x, yv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10.5, fontweight="bold",
                                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.75), zorder=6)
        top = max([v[0] for k, v in rows.items() if k[0] == lev] + list(exp))
        ax.set_ylim(0, top * 1.22)
        for e in exp:
            ax.axhline(e, color="#111111", lw=1.8, ls="--", zorder=4)
            ax.annotate(f"expected count {e:.1f}", xy=(1, e), xycoords=("axes fraction", "data"), xytext=(-6, 5), textcoords="offset points",
                        ha="right", fontsize=11, fontweight="bold", zorder=5)
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels([label[m] for m in methods])
        ax.set(ylabel="Breaches (count, out of sample)")
        ax.set_title(f"{lev}% VaR, upper tail, 1 day", fontsize=14)
        ax.grid(axis="x", visible=False)
    fig.legend(handles=[Patch(fc=C[MLAB[m]], label=MLAB[m]) for m in MODELS], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("VaR backtest, rate-rise risk: do the models breach as often as expected?", fontsize=16, fontweight="bold", y=1.03)
    fig.tight_layout()
    return save(fig, out, "fig6_var_backtest_up")


# ------------------------------------------------------------------ Fig 7  out-of-sample race
def fig7(S: Source, out: Path):
    r = S.csv("m1/race_summary.csv")
    need = {"h", "rmse_rw_bp", "rmse_m0_bp", "rmse_m1_bp", "p_boot M1 vs M0"}
    if not need <= set(r.columns):
        raise Missing(f"m1/race_summary.csv: columns {sorted(need - set(r.columns))} absent")
    hs = list(r["h"])
    fig, ax = plt.subplots(figsize=(11, 5.6))
    w = 0.26
    for j, mod in enumerate(MODELS):
        xs = np.arange(len(hs)) + (j - 1) * w
        ys = r[f"rmse_{mod}_bp"].to_numpy(float)
        ax.bar(xs, ys, width=w * 0.92, color=C[MLAB[mod]], label=MLAB[mod], zorder=3)
        for hh, x, yv in zip(hs, xs, ys):
            S.log("m1/race_summary.csv", f"h={hh}.rmse_{mod}_bp", yv)
            ax.annotate(fmt(yv), xy=(x, yv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=11, fontweight="bold")
    ticks = []
    for hh, p in zip(hs, r["p_boot M1 vs M0"]):
        S.log("m1/race_summary.csv", f"h={hh}.p_boot M1 vs M0", float(p))
        ticks.append(f"{int(hh)} day{'s' if hh != 1 else ''}\nCW p (M1 vs M0) = {pfmt(float(p))}")
    ax.set_xticks(np.arange(len(hs)))
    ax.set_xticklabels(ticks)
    ax.set(ylabel="Out-of-sample RMSE (bp)", xlabel="Forecast horizon (CW = Clark-West bootstrap p-value)",
           title="Out-of-sample race: does M1 forecast better than M0?")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left")
    return save(fig, out, "fig7_oos_race")


# ------------------------------------------------------------------ Fig 8  horizon extension, down tail
def fig8(S: Source, out: Path):
    b = S.csv("horizons/breaches.csv")
    need = {"target", "model", "method", "tail", "level", "rate_all_pct"}
    if not need <= set(b.columns):
        raise Missing(f"horizons/breaches.csv: columns {sorted(need - set(b.columns))} absent")
    d = b[(b["tail"] == "down") & np.isclose(b["level"], 0.95)]
    if d.empty:
        raise Missing("horizons/breaches.csv: no down-tail 95% rows")
    targets = [t for t in ("h5", "h20", "h60", "avg60") if t in set(d["target"])]
    tl = {"h5": "5 days", "h20": "20 days", "h60": "60 days", "avg60": "60-day\naverage"}
    methods = [m for m in ("normal", "garch") if m in set(d["method"])]
    ml = {"normal": "Gaussian", "garch": "GARCH-t"}
    fig, axes = plt.subplots(1, len(methods), figsize=(7.4 * len(methods), 5.8), sharey=True)
    axes = np.atleast_1d(axes)
    w = 0.26
    for ax, meth in zip(axes, methods):
        for j, mod in enumerate(MODELS):
            xs = np.arange(len(targets)) + (j - 1) * w
            ys = []
            for t in targets:
                s = d[(d["method"] == meth) & (d["model"] == mod) & (d["target"] == t)]
                if s.empty:
                    raise Missing(f"horizons/breaches.csv: row {meth}/{mod}/{t} absent")
                ys.append(float(s["rate_all_pct"].iloc[0]))
                S.log("horizons/breaches.csv", f"down 95% {meth}/{mod}/{t}.rate_all_pct", ys[-1])
            ax.bar(xs, ys, width=w * 0.92, color=C[MLAB[mod]], label=MLAB[mod], zorder=3)
            for x, yv in zip(xs, ys):
                if 3.6 <= yv <= 6.4:                                                   # label would sit on the 5% line: put it inside the bar
                    ax.annotate(fmt(yv), xy=(x, yv), xytext=(0, -4), textcoords="offset points", ha="center", va="top", fontsize=10,
                                fontweight="bold", color="white", zorder=6)
                else:
                    ax.annotate(fmt(yv), xy=(x, yv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10, fontweight="bold",
                                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.75), zorder=6)
        ax.axhline(5, color="#111111", lw=1.8, ls="--", zorder=4, label="5% target")
        ax.set_xticks(np.arange(len(targets)))
        ax.set_xticklabels([tl[t] for t in targets])
        ax.set(xlabel="Forecast horizon")
        ax.set_title(f"{ml[meth]} VaR, 95%, lower tail", fontsize=14)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Breach rate over all origins (%)")
    axes[0].legend(ncol=4, loc="upper left")
    fig.suptitle("Longer horizons, rate-fall risk: how often is the 95% line crossed?", fontsize=16, fontweight="bold", y=1.03)
    fig.tight_layout()
    return save(fig, out, "fig8_horizon_down_tail")


FIGS = [(1, "3.1 / 3.4 Data and Gregory-Hansen break", fig1), (2, "3.2 Validating the test battery", fig2),
        (3, "3.3 Gate (M0)", fig3), (4, "3.5 / 3.6 Calibration with break, nested F-test", fig4),
        (5, "3.8 EVT tail check", fig5), (6, "3.9 VaR backtest, up tail", fig6),
        (7, "3.10 Out-of-sample race", fig7), (8, "3.11 Horizon extension, down tail", fig8)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", type=int, nargs="*", help="figure numbers to draw (default all)")
    a = ap.parse_args(argv)
    style()
    S, out = Source(a.results, a.data), Path(a.out)
    done, skipped = [], []
    for n, sub, fn in FIGS:
        if a.only and n not in a.only:
            continue
        S.fig = f"fig{n}"
        try:
            p = fn(S, out)
            done.append((n, sub, p))
            print(f"PRODUCED fig {n} ({sub}) -> {p}")
        except Missing as e:
            skipped.append((n, sub, str(e)))
            print(f"SKIPPED fig {n} ({sub}): {e}")
    if S.trace:
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(S.trace).to_csv(out / "trace_log.csv", index=False)
    print(f"\n{len(done)} produced, {len(skipped)} skipped. Value trace: {out / 'trace_log.csv'}")
    print("No figure for 3.7 (comparison table in the prose) or 3.12 (S-REIT transmission: not built).")
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())

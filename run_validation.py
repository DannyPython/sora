"""Size and power of the project's tests on simulated data with known truth (Proposal 4.4, 4.7; ssef/validate_tests.py).
Opt-in: it is NOT part of run_m0.py / run_m1.py. Writes every table + headline.csv + run_info.json to
results/validation/ and prints the headline numbers (the long report is optional).

    python run_validation.py                       # 400 datasets per process, 99 bootstrap draws (estimate printed first)
    python run_validation.py --fast                # 100 datasets, 49 draws, for checking the code
    python run_validation.py --sims 200            # fewer datasets: about half the time, Monte Carlo error about 1.5 pp
    python run_validation.py --resume              # continue an interrupted run from out/validation_raw_partial.csv
    python run_validation.py --workers 1           # no multiprocessing
    python run_validation.py --anchor 0.5:est 1:-0.05   # your own M1-true cases, beta1:speed ('est' = fitted speed)
    python run_validation.py --no-break            # skip the level-shift case
    python run_validation.py --no-ecm-gate         # skip the ECM bootstrap gate (saves about a third of the time)
    python run_validation.py --report              # also print the plain-language report

While it runs, a progress line with the elapsed and remaining time goes to stderr (--quiet hides it) and every finished
dataset is saved to results/validation/validation_raw_partial.csv. Ctrl-C stops the run and still prints and saves the
results of the datasets finished so far (marked partial); --resume continues where it stopped.

The processes are built from the fitted M0 / M1 of run_m1.py (same data, lags, break date), so the answer is about
THIS sample size and THIS speed of reversion. Change --anchor to ask how fast SORA would have to adjust for a
real anchor to be detected.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # one thread per process: parallel workers must
    os.environ.setdefault(_v, "1")                                              # not fight over the cores (set before numpy loads)

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from ssef import cointegration as C
from ssef import loaders, provenance, report
from ssef import restricted_ecm as E
from ssef import validate_tests as vt
from ssef.ols import subset


def parse_anchor(s: str):
    beta, _, speed = s.partition(":")
    return float(beta), (None if speed in ("", "est") else float(speed))


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--p", default="bic", help="lags of dr: an integer or 'bic' (as in run_m1)")
    ap.add_argument("--pmax", type=int, default=10)
    ap.add_argument("--sims", type=int, default=400, help="simulated datasets per process")
    ap.add_argument("--B", type=int, default=99, help="bootstrap draws inside each test")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--anchor", nargs="+", default=["0.25:est", "1:est", "1:-0.03"],
                    help="M1-true cases as beta1:speed, speed 'est' = the fitted speed of adjustment")
    ap.add_argument("--break-date", default=None, help="level-shift date (default: Gregory-Hansen date of the data)")
    ap.add_argument("--no-break", action="store_true")
    ap.add_argument("--no-ecm-gate", action="store_true")
    ap.add_argument("--null", choices=["unit_root", "fitted"], default="unit_root")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="parallel processes (1 = none)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/validation_raw_partial.csv")
    ap.add_argument("--quiet", action="store_true", help="no progress line")
    ap.add_argument("--slow", action="store_true", help="use nested.py's bootstrap (same numbers, about 5x slower)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--report", action="store_true", help="also print the plain-language report")
    ap.add_argument("--out", default="results/validation")
    a = ap.parse_args(argv)
    if a.fast:
        a.sims, a.B = 100, 49
    return a


class Progress:
    """One line on stderr every few percent (or 20 s): datasets done, elapsed and remaining time."""

    def __init__(self, quiet: bool, every: float = 0.05):
        self.quiet, self.every, self.t0, self.last_t, self.last_frac = quiet, every, time.time(), time.time(), 0.0

    def __call__(self, done: int, total: int):
        if self.quiet or total == 0:
            return
        now, frac = time.time(), done / total
        if done == total or frac - self.last_frac >= self.every or now - self.last_t >= 20:
            el = now - self.t0
            eta = el / frac * (1 - frac) if frac > 0 else float("nan")
            print(f"  [{done:>5}/{total}] {frac:4.0%}  elapsed {vt.fmt_duration(el)}  remaining about {vt.fmt_duration(eta)}",
                  file=sys.stderr, flush=True)
            self.last_t, self.last_frac = now, frac


def compute(a, progress=None) -> dict:
    r = loaders.load_sora(start=a.start, end=a.end)
    df = loaders.build_dataset(r, loaders.load_sofr(), loaders.make_z(loaders.load_usdsgd()))
    p = int(E.select_lags(df, a.pmax, 0, True)["bic"].idxmin()) if str(a.p).lower() == "bic" else int(a.p)
    m1 = E.fit_ecm(df, p, 0, True)
    m0 = subset(m1.fit, E.nested_columns(m1.fit.names))                 # M0 = M1 minus SOFR / FX, same sample
    bd, shift = None, 0.0
    if not a.no_break:
        bd = pd.Timestamp(a.break_date) if a.break_date else C.gregory_hansen(df["r"], df["x"], "C", p, n_sim=0, dates=df.index)["break_date"]
        shift = E.fit_ecm(df, p, 0, True, break_date=bd).level_shift
    dgps = vt.make_dgps(df, m1, m0, [parse_anchor(s) for s in a.anchor], bd, shift)
    n_total = a.sims * len(dgps)
    ctx = vt.make_context(df, p, dgps, m1, m0, a.B, a.null, not a.no_ecm_gate, fast=not a.slow)
    per = vt.seconds_per_dataset(ctx, a.seed)
    est = vt.estimate_seconds(per, n_total, a.workers)
    if not a.quiet:
        print(f"{n_total} datasets ({len(dgps)} processes x {a.sims}), {a.B} bootstrap draws each: {per:.2f} s per dataset on one core;"
              f" estimated {vt.fmt_duration(est)} on {a.workers} worker(s). Ctrl-C keeps what is finished.", file=sys.stderr, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    raw = vt.run_mc(df, p, dgps, m1, m0, a.sims, a.B, a.seed, a.workers, a.null, not a.no_ecm_gate, fast=not a.slow,
                    progress=progress if progress is not None else Progress(a.quiet), checkpoint=out / CHECKPOINT, resume=a.resume)
    table = vt.rejection_table(raw, a.alpha) if len(raw) else pd.DataFrame()
    return {"df": df, "p": p, "m1": m1, "dgps": dgps, "raw": raw, "table": table, "wide": vt.wide(table) if len(table) else table,
            "seconds": time.time() - t0, "break_date": bd, "level_shift": shift, "per_dataset": per, "estimate": est,
            "interrupted": bool(raw.attrs.get("interrupted")), "expected": n_total, "completed": len(raw)}


CHECKPOINT = "validation_raw_partial.csv"

HEADLINE_TESTS = (("classical", "classical_f_pct"), ("hac", "hac_wald_pct"), ("boot", "bootstrap_f_pct"),
                  ("boot_break", "bootstrap_f_true_break_pct"), ("eg", "engle_granger_pct"),
                  ("ecm_gate", "ecm_bootstrap_gate_pct"), ("cusum", "cusum_pct"))


def headline(R: dict, a) -> pd.DataFrame:
    """The numbers that matter, one per row (section, metric, value). Units are in the metric name. One section per
    simulated process: the share (%) of datasets in which each test rejected at alpha. Where the test's null is true
    this is its SIZE (should be alpha; for the two gates a rejection is a FALSE PASS), where it is false it is POWER.
    Confidence intervals and the reading of every cell are in validation_rejection.csv."""
    t, df = R["table"], R["df"]
    rows = [("data", "n_obs", len(df)), ("data", "start", str(df.index[0].date())), ("data", "end", str(df.index[-1].date())),
            ("data", "dr_lags", R["p"]), ("data", "sims_per_process", a.sims), ("data", "bootstrap_draws", a.B),
            ("data", "alpha_pct", a.alpha * 100), ("data", "null_of_anchor_test", a.null),
            ("data", "break_date", str(R["break_date"].date()) if R["break_date"] is not None else "none"),
            ("data", "datasets_completed", R["completed"]), ("data", "datasets_expected", R["expected"]),
            ("data", "partial_run", R["interrupted"]), ("data", "run_seconds", R["seconds"]),
            ("data", "seconds_per_dataset_one_core", R["per_dataset"]), ("data", "workers", a.workers),
            ("fitted_m1", "a_adjustment_per_day", R["m1"].a), ("fitted_m1", "kappa_per_yr", R["m1"].kappa),
            ("fitted_m1", "beta1_long_run_slope", R["m1"].beta1)]
    for d in R["dgps"]:
        g = t[t["dgp"] == d.name].set_index("test")
        if g.empty:                                                           # interrupted before this process had a dataset
            rows.append((d.name, "truth", d.note))
            rows.append((d.name, "datasets_completed", 0))
            continue
        rows.append((d.name, "truth", d.note))
        for test, name in HEADLINE_TESTS:
            if test in g.index:
                rows.append((d.name, name, g.loc[test, "rate"] * 100))
        rows.append((d.name, "fitted_c1_in_0_1_pct", g.loc["c1_in_(0,1)", "rate"] * 100))
    flagged = t[t["reading"].isin(["oversized", "false pass", "conservative"])]
    rows.append(("flags", "n_oversized_or_false_pass", int(flagged["reading"].isin(["oversized", "false pass"]).sum())))
    rows.append(("flags", "n_conservative", int((flagged["reading"] == "conservative").sum())))
    return pd.DataFrame(rows, columns=["section", "metric", "value"])


def print_report(R: dict, a) -> None:
    """The long plain-language report (--report)."""
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", lambda v: f"{v:.3f}")
    print(f"{len(R['df'])} daily obs, {R['p']} lags of d r; fitted a = {R['m1'].a:.4f} (kappa {R['m1'].kappa:.2f}/yr), "
          f"fitted beta1 = {R['m1'].beta1:.2f}.")
    print(f"{R['completed']} of {R['expected']} datasets ({a.sims} per process planned), {a.B} bootstrap draws per test, alpha = {a.alpha}; {R['seconds']:.0f}s.\n")
    for d in R["dgps"]:
        print(f"  {d.name:<22}{'H0 true ' if d.h0_true else 'H0 false'}  {d.note}")
    print("\nShare of simulated datasets with p < alpha. Where the test's null is true this is its SIZE (should be alpha; for the")
    print("gates a rejection is a FALSE PASS); where it is false it is POWER. CUSUM's null is stability, false only in m0_break.")
    print(R["wide"].rename(columns=vt.LABELS).to_string())
    over = R["table"][R["table"]["reading"].isin(["oversized", "false pass"])]
    if len(over):
        print("\nOversized or false pass (interval above alpha): " + "; ".join(f"{r_['dgp']} | {vt.LABELS[r_['test']]} {r_['rate']:.1%}" for _, r_ in over.iterrows()))
    c1 = R["table"][R["table"]["test"] == "c1_in_(0,1)"]
    if (c1["dgp"] == "spurious").any():
        print(f"Share of fitted c1 inside (0,1) when r is a random walk: {float(c1[c1['dgp'] == 'spurious']['rate'].iloc[0]):.1%} "
              "(the c1 check cannot flag a unit root by itself).")
    print("Reading: a 'fail to reject' is informative only where the H0-false rows show high power; the speed of reversion matters.")


def save(R: dict, a, out: Path) -> pd.DataFrame:
    h = headline(R, a)
    h.to_csv(out / "headline.csv", index=False)
    R["raw"].to_csv(out / "validation_raw.csv", index=False)
    R["table"].to_csv(out / "validation_rejection.csv", index=False)
    R["wide"].to_csv(out / "validation_rejection_wide.csv")
    provenance.write(out / "run_info.json", provenance.run_info(R["df"], vars(a), {"p_used": R["p"], "break_date": str(R["break_date"]),
                                                                                    "partial_run": R["interrupted"]}))
    if not R["interrupted"]:                                                                 # finished: the checkpoint is no longer needed
        (out / CHECKPOINT).unlink(missing_ok=True)
        (out / CHECKPOINT).with_suffix(".json").unlink(missing_ok=True)
    return h


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = compute(a)
    if not R["completed"]:
        print("No dataset finished: nothing to report.")
        return R
    h = save(R, a, out)
    title = "Size and power of the tests on simulated data with known truth - headline numbers"
    print(report.format_headline(h, title + (" (PARTIAL RUN)" if R["interrupted"] else "")))
    if R["interrupted"]:
        print(f"\nInterrupted: {R['completed']} of {R['expected']} datasets finished, so the rates above are noisier than a full run."
              f"\nContinue with: python run_validation.py --resume --out {out}  (same settings)")
    if a.report:
        print("\n" + "=" * 78 + "\n")
        print_report(R, a)
    print(f"\nAll tables saved in: {out}")
    return R


if __name__ == "__main__":
    main()

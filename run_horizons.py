"""Longer-horizon VaR test: RW, M0 and M1 with and without GARCH at 5, 20 and 60 days and on the 60-day average of SORA.
The design is fixed in PLAN_HORIZONS.md (written before the first run). Writes every table + headline.csv + run_info.json
to results/horizons/ and prints the headline numbers.

    python run_horizons.py            # the plan (a few minutes)
    python run_horizons.py --fast     # fewer origins and paths, to check the code -> results/horizons_fast/ (NOT the plan)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from ssef import backtest as bt
from ssef import loaders, paths, provenance, report

PLAN = Path(__file__).resolve().parent / "PLAN_HORIZONS.md"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="every 10th origin, 300 paths: a code check, not the plan")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    a.p, a.window, a.refit, a.seed = 8, 500, 20, 2027                     # fixed by the plan
    a.n_paths, a.every, a.n_ref = (300, 10, 500) if a.fast else (5000, 1, 4000)
    a.out = a.out or ("results/horizons_fast" if a.fast else "results/horizons")
    return a


def compute(df: pd.DataFrame, a) -> dict:
    def progress(i, n, sec):
        if i % 50 == 0 or i == n:
            print(f"  origin {i}/{n}, {sec:.0f} s", file=sys.stderr, flush=True)
    fc, gp = paths.horizon_var(df, a.p, a.window, a.n_paths, a.refit, a.seed, every=a.every, progress=progress)
    R = {"df": df, "fc": fc, "garch": gp, "primary": paths.compare(fc, "up", 0.95, a.n_ref, a.seed)}
    R["secondary"] = pd.concat([paths.compare(fc, t, L, a.n_ref, a.seed).drop(columns="p_holm").assign(tail=t, level=L)
                                for t, L in paths.QUANTS if (t, L) != ("up", 0.95)], ignore_index=True)
    R["breaches"], R["errors"] = paths.breaches(fc), paths.point_errors(fc)
    sep = R["breaches"].drop_duplicates("target").set_index("target")["N_separate"]
    R["power"] = pd.concat([bt.kupiec_power(int(N), 1 - L).assign(target=t) for t, N in sep.items() for L in (0.95, 0.99)],
                           ignore_index=True)
    return R


def headline(R: dict, a) -> pd.DataFrame:
    df, fc = R["df"], R["fc"]
    rows = [("data", "n_obs", len(df)), ("data", "end", str(df.index[-1].date())), ("data", "first_origin", str(fc["origin"].min().date())),
            ("data", "paths", a.n_paths), ("data", "origins_used", "every day" if a.every == 1 else f"every {a.every}th (NOT the plan)"),
            ("data", "garch_share_converged", float(R["garch"]["converged"].mean())),
            ("data", "share_of_refits_not_reverting_m0", float((R["garch"].loc[R["garch"]["model"] == "m0", "a"] >= 0).mean())),
            ("data", "share_of_refits_not_reverting_m1", float((R["garch"].loc[R["garch"]["model"] == "m1", "a"] >= 0).mean()))]
    for _, s in R["primary"].iterrows():
        sec = "A_garch_vs_normal_up95" if s["family"] == "A" else "B_models_under_garch_up95"
        rows.append((sec, f"{s['target']:<6} {s['test']}", f"loss {s['loss_first_bp']:.2f} -> {s['loss_second_bp']:.2f} bp "
                     f"({s['gain_pct']:+.1f}%)  p {s['p_second_better']:.3f}  Holm {s['p_holm']:.3f}"))
    b = R["breaches"]
    for _, s in b[(b["level"] == 0.95) & (b["tail"] == "up")].iterrows():
        rows.append(("breaches_up95", f"{s['target']:<6} {s['model']} {s['method']}", f"{s['breaches']}/{s['expected']:.1f} of "
                     f"{s['N_separate']}  p {s['p_binom']:.3f}  all origins {s['rate_all_pct']:.1f}% (target 5%)"))
    pw = R["power"]
    for _, s in pw[(pw["true_rate_multiple"] == 2.0) & (pw["level"] == 0.95)].iterrows():
        rows.append(("power_95", f"{s['target']} chance to notice a doubled breach rate", float(s["power"])))
    e = R["errors"]
    for _, s in e[e["method"] == "garch"].iterrows():
        rows.append(("path_mean_error", f"{s['target']:<6} {s['model']}", f"RMSE {s['rmse_bp']:.1f} bp, mean error {s['mean_error_bp']:+.1f} bp"))
    return pd.DataFrame(rows, columns=["section", "metric", "value"])


def save(R: dict, a, out: Path) -> pd.DataFrame:
    h = headline(R, a)
    h.to_csv(out / "headline.csv", index=False)
    for nm in ("primary", "secondary", "breaches", "errors", "power"):
        R[nm].to_csv(out / f"{nm}.csv", index=False)
    R["fc"].to_csv(out / "var_forecasts.csv", index=False)
    R["garch"].to_csv(out / "garch_params.csv", index=False)
    provenance.write(out / "run_info.json", provenance.run_info(R["df"], vars(a), {"plan_sha256": provenance._sha(PLAN)}))
    return h


def main(argv=None, df: pd.DataFrame | None = None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = loaders.build_dataset(loaders.load_sora(), loaders.load_sofr(), loaders.make_z(loaders.load_usdsgd()))
    R = compute(df, a)
    h = save(R, a, out)
    print(report.format_headline(h, "Longer-horizon VaR: RW, M0, M1 with and without GARCH (PLAN_HORIZONS.md) - headline numbers"))
    print(f"\nAll tables saved in: {out}")
    return R


if __name__ == "__main__":
    main()

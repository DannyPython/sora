"""S-REIT interest-cost scenarios (Proposal 4.8). The design is fixed in PLAN_SREIT.md. Reads data/sreits.csv, writes every
table + headline.csv + run_info.json to results/sreit/ and prints the headline numbers.

    python run_sreit.py
    python run_sreit.py --fast        # 1,000 paths: a code check, not the plan
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ssef import loaders, provenance, report, sreit

ROOT = Path(__file__).resolve().parent
PLAN, DATA = ROOT / "PLAN_SREIT.md", ROOT / "data" / "sreits.csv"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    a.n_paths = 1000 if a.fast else 10_000
    a.out = a.out or ("results/sreit_fast" if a.fast else "results/sreit")
    return a


def compute(df: pd.DataFrame, reits: pd.DataFrame, a) -> dict:
    scen, fits = sreit.rate_scenarios(df, n_paths=a.n_paths)
    return {"df": df, "reits": reits, "scen": scen, "fits": fits, "cost": sreit.cost_table(reits, scen),
            "check": sreit.check_against_reits(reits)}


def headline(R: dict, a) -> pd.DataFrame:
    df, c = R["df"], R["cost"]
    rows = [("data", "sora_last_date", str(df.index[-1].date())), ("data", "sora_last_pct", float(df["r"].iloc[-1] * 100)),
            ("data", "paths", a.n_paths), ("data", "reits", len(R["reits"])),
            ("data", "reit_rows_with_unverified_figures", int(R["reits"].get("verified", pd.Series("yes", index=R["reits"].index))
                                                                 .astype(str).str.lower().ne("yes").sum()))]
    for (m, me, s), dr in R["scen"].items():
        rows.append(("loan_rate_change_pp", f"{m} {me} sofr {s}",
                     f"mean {np.mean(dr):+.2f}  p95 {np.quantile(dr, .95):+.2f}  p99 {np.quantile(dr, .99):+.2f}"))
    g = c[(c["method"] == "garch") & (c["sofr"] == "drawn")]
    for _, s in g.iterrows():
        rows.append(("extra_interest_garch", f"{s['ticker']} {s['model']}",
                     f"mean {s['extra_interest_sgd_m_mean']:+.1f}  p95 {s['extra_interest_sgd_m_p95']:+.1f}  S$m  "
                     f"(p95 = {s['pct_of_distributable_income_p95']:+.1f}% of distributable income; ICR {s['icr_at_p95']:.2f}x)"))
    for tk, s in R["check"].iterrows():
        rows.append(("check_plus_100bp", tk, f"ours {s['ours_pct_of_distributable_income']:+.1f}%  REIT says "
                     f"{s.get('reit_disclosed_pct', np.nan):+.1f}%"))
    return pd.DataFrame(rows, columns=["section", "metric", "value"])


def save(R: dict, a, out: Path) -> pd.DataFrame:
    h = headline(R, a)
    h.to_csv(out / "headline.csv", index=False)
    R["cost"].to_csv(out / "cost_scenarios.csv", index=False)
    R["check"].to_csv(out / "check_against_reits.csv")
    pd.DataFrame([{"model": m} | f.as_dict() for m, f in R["fits"].items()]).to_csv(out / "garch_params.csv", index=False)
    info = provenance.run_info(R["df"], vars(a), {"plan_sha256": provenance._sha(PLAN),
                                                  "reits_sha256": provenance._sha(Path(a.data))})
    provenance.write(out / "run_info.json", info)
    return h


def main(argv=None, df: pd.DataFrame | None = None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = loaders.build_dataset(loaders.load_sora(), loaders.load_sofr(), loaders.make_z(loaders.load_usdsgd()))
    R = compute(df, sreit.load_reits(a.data), a)
    h = save(R, a, out)
    print(report.format_headline(h, "S-REIT interest-cost SCENARIOS over one year (PLAN_SREIT.md) - headline numbers"))
    print("\nOne-year figures are scenarios, not validated forecasts (see PLAN_HORIZONS.md).")
    print(f"All tables saved in: {out}")
    return R


if __name__ == "__main__":
    main()

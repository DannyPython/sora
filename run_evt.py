"""EVT validation of the M0 and M1 residuals (Proposal 4.6, Blueprint 6.4; ssef/evt.py). Writes every table +
headline.csv + run_info.json to results/evt/ and prints the headline numbers (the long report is optional).

    python run_evt.py                  # 200 bootstrap draws per fit (about 1 minute)
    python run_evt.py --fast           # 50 draws (about 15 seconds), for checking the code
    python run_evt.py --q-compare 0.95 # threshold quantile of the M0 vs M1 comparison and the episode check
    python run_evt.py --fit pwm        # probability-weighted moments instead of maximum likelihood
    python run_evt.py --report         # also print the plain-language report

Same data, lags and sample as run_m1.py; M0 is the ECM without SOFR and FX on the SAME sample as M1, and both
residual series are standardised by their own sd before any tail is compared (Proposal 4.6).
Plot data: results/evt/mean_excess.csv (threshold vs mean excess) and threshold_table.csv (xi, KS p-value by threshold).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ssef import evt, loaders, provenance, report
from ssef import restricted_ecm as E


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--p", default="bic", help="lags of dr: an integer or 'bic' (as in run_m1)")
    ap.add_argument("--pmax", type=int, default=10)
    ap.add_argument("--no-fx", action="store_true")
    ap.add_argument("--sofr-lag", choices=["strict", "same-day"], default="strict")
    ap.add_argument("--B", type=int, default=200, help="parametric-bootstrap draws for each KS p-value")
    ap.add_argument("--B-compare", type=int, default=300, help="paired block-bootstrap draws for M0 vs M1")
    ap.add_argument("--fit", choices=["mle", "pwm"], default="mle")
    ap.add_argument("--q-compare", type=float, default=0.90, help="threshold quantile for the M0 vs M1 comparison and episodes")
    ap.add_argument("--window-days", type=int, default=120, help="length of the 'one episode' window")
    ap.add_argument("--gap-days", type=int, default=7, help="a gap longer than this starts a new cluster of exceedances")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--report", action="store_true", help="also print the plain-language report")
    ap.add_argument("--policy", choices=["none", "slope", "all"], default="none",
                    help="MAS policy stance in M1's anchor, as in run_m1.py --policy")
    ap.add_argument("--filter", choices=["none", "garch"], default="none",
                    help="garch: divide each model's residuals by their GARCH(1,1)-t volatility first (conditional EVT)")
    ap.add_argument("--out", default=None, help="output folder (default results/evt[_garch][_policy_<coding>])")
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = ("results/evt" + ("_garch" if a.filter == "garch" else "")
                 + ("" if a.policy == "none" else f"_policy_{a.policy}"))
    if a.fast:
        a.B, a.B_compare = 50, 100
    return a


def compute(a) -> dict:
    r = loaders.load_sora(start=a.start, end=a.end)
    fx_ok = (not a.no_fx) and loaders.FX_CSV.exists()
    z = loaders.make_z(loaders.load_usdsgd()) if fx_ok else None
    policy = loaders.load_policy() if a.policy != "none" else None
    df = loaders.build_dataset(r, loaders.load_sofr(), z, a.sofr_lag == "strict", policy,
                               a.policy if policy is not None else "slope")
    with_z = "z" in df
    p = int(E.select_lags(df, a.pmax, 0, with_z)["bic"].idxmin()) if str(a.p).lower() == "bic" else int(a.p)
    u = evt.standardised_residuals(df, p, with_z)
    R = {"df": df, "p": p, "with_z": with_z}
    if a.filter == "garch":
        u, R["garch"] = evt.garch_filter(u)
    R["u"] = u
    R["table"] = evt.threshold_table(u, B=a.B, seed=a.seed, fit=a.fit)
    R["chosen"] = evt.choose_threshold(R["table"])
    R["mean_excess"] = pd.concat({(m, t): evt.mean_excess(sgn * s.to_numpy()) for m, s in u.items()
                                  for t, sgn in evt.TAILS.items()}, names=["model", "tail"]).reset_index(level=[0, 1])
    R["compare"] = pd.DataFrame([{"tail": t} | evt.compare_models(sgn * u["M0"].to_numpy(), sgn * u["M1"].to_numpy(), a.q_compare,
                                                                   a.B_compare, seed=a.seed, fit=a.fit)
                                 for t, sgn in evt.TAILS.items()])
    ep, wo = [], []
    for m, s in u.items():
        for t, sgn in evt.TAILS.items():
            e = evt.episodes(sgn * s, a.q_compare, a.gap_days, a.window_days)
            ep.append({"model": m, "tail": t} | e)
            wo.append({"model": m, "tail": t, "window_start": e["densest_window_start"]}
                      | evt.without_window(sgn * s, a.q_compare, e["densest_window_start"], a.window_days, B=a.B, seed=a.seed, fit=a.fit))
    R["episodes"], R["without_window"] = pd.DataFrame(ep), pd.DataFrame(wo)
    return R


def headline(R: dict, a) -> pd.DataFrame:
    """The numbers that matter, one per row (section, metric, value). Units are in the metric name; the full tables
    (every threshold, the mean-excess curve, residuals) are in the CSV files."""
    df, t, cmp_, ep, wo = R["df"], R["table"], R["compare"], R["episodes"], R["without_window"]
    qc = a.q_compare
    rows = [("data", "n_obs", len(df)), ("data", "start", str(df.index[0].date())), ("data", "end", str(df.index[-1].date())),
            ("data", "dr_lags", R["p"]), ("data", "fx_term", R["with_z"]), ("data", "gpd_fit", a.fit),
            ("data", "threshold_quantile_main", qc), ("data", "bootstrap_draws_ks", a.B),
            ("data", "episode_window_days", a.window_days), ("data", "filter", a.filter), ("data", "policy_stance", a.policy)]
    if "garch" in R:
        for m, g in R["garch"].iterrows():
            rows += [("garch", f"persistence_{m.lower()}", g["persistence"]), ("garch", f"nu_{m.lower()}", g["nu"]),
                     ("garch", f"half_life_days_{m.lower()}", g["half_life_days"])]
    for tail in evt.TAILS:
        sel = t[(t["tail"] == tail) & np.isclose(t["q"], qc)].set_index("model")
        c = cmp_[cmp_["tail"] == tail].iloc[0]
        sec = f"tail_{tail}"
        for name, col in (("n_exceedances", "n_exc"), ("xi", "xi"), ("xi_se", "se_xi"), ("ks_p", "KS_p"), ("q99_sd_units", "q99")):
            for m in sel.index:
                rows.append((sec, f"{name}_{m.lower()}", sel.loc[m, col]))
        for m in sel.index:
            g = t[(t["tail"] == tail) & (t["model"] == m)]
            rows += [(sec, f"xi_min_across_thresholds_{m.lower()}", float(g["xi"].min())),
                     (sec, f"xi_max_across_thresholds_{m.lower()}", float(g["xi"].max()))]
        rows += [(sec, "xi_m1_minus_m0", c["d_xi"]), (sec, "xi_m1_minus_m0_ci_low", c["d_xi_lo"]),
                 (sec, "xi_m1_minus_m0_ci_high", c["d_xi_hi"]), (sec, "q99_m1_minus_m0_sd_units", c["d_quantile"]),
                 (sec, "q99_m1_minus_m0_ci_low", c["d_quantile_lo"]), (sec, "q99_m1_minus_m0_ci_high", c["d_quantile_hi"])]
        sec = f"episodes_{tail}"
        e = ep[ep["tail"] == tail].set_index("model")
        w = wo[wo["tail"] == tail].set_index("model")
        for m in e.index:
            rows += [(sec, f"clusters_{m.lower()}", int(e.loc[m, "clusters"])),
                     (sec, f"share_in_densest_window_pct_{m.lower()}", e.loc[m, "share_in_densest_window"] * 100)]
        for m in e.index:
            rows.append((sec, f"densest_window_start_{m.lower()}", str(e.loc[m, "densest_window_start"].date())))
        for m in w.index:
            rows += [(sec, f"n_exceedances_without_{m.lower()}", int(w.loc[m, "n_exc"])),
                     (sec, f"xi_without_window_{m.lower()}", w.loc[m, "xi"]),
                     (sec, f"ks_p_without_window_{m.lower()}", w.loc[m, "KS_p"])]
    for _, c in R["chosen"].iterrows():
        rows.append(("threshold_rule", f"q_{c['model'].lower()}_{c['tail']}", c["q"]))
    return pd.DataFrame(rows, columns=["section", "metric", "value"])


def print_report(R: dict, a) -> None:
    """The long plain-language report (--report)."""
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", lambda v: f"{v:.3f}")
    print(f"{len(R['df'])} daily obs, {R['p']} lags of d r, {a.fit.upper()} fit; KS p-values by parametric bootstrap ({a.B} draws).")
    print("'up' = rate rises (S-REIT borrower's risk), 'down' = rate falls. xi > 0: heavier than exponential.\n")
    t = R["table"]
    print(t[["model", "tail", "q", "thr", "n_exc", "xi", "se_xi", "KS_p", "q99"]].to_string(index=False))
    print("\nM0 vs M1 (paired block bootstrap, same dates):")
    print(R["compare"][["tail", "q", "xi_M0", "xi_M1", "d_xi", "d_xi_lo", "d_xi_hi", "d_quantile", "d_quantile_lo", "d_quantile_hi"]].to_string(index=False))
    print("\nHow many separate episodes? (densest window; clusters = runs separated by more than the gap)")
    print(R["episodes"][["model", "tail", "n_exc", "clusters", "share_in_densest_window", "densest_window_start"]].to_string(index=False))
    print("\nTail shape without the densest window (threshold kept at its full-sample value):")
    print(R["without_window"][["model", "tail", "window_start", "n_exc", "xi", "se_xi", "KS_p"]].to_string(index=False))
    print("\nReading:")
    for _, c in R["compare"].iterrows():
        inc = c["d_xi_lo"] <= 0 <= c["d_xi_hi"]
        print(f"  {c['tail']:>4}: M1 - M0 shape difference {'includes' if inc else 'excludes'} 0 -> "
              + ("the tails of M0 and M1 cannot be told apart." if inc else "the tails differ."))
    sel = t[np.isclose(t["q"], a.q_compare)]
    flat = sel[(sel["xi"] - 1.96 * sel["se_xi"]) <= 0]
    if len(flat):
        print(f"  {len(flat)} of {len(sel)} fits at q={a.q_compare:g} have a 95% band for xi that includes 0: a heavy tail is not established there.")
    print("  See the 'without the densest window' table: a large change in xi means the tail rests on one episode.")


def save(R: dict, a, out: Path) -> pd.DataFrame:
    h = headline(R, a)
    h.to_csv(out / "headline.csv", index=False)
    R["table"].to_csv(out / "threshold_table.csv", index=False)
    R["chosen"].to_csv(out / "threshold_rule.csv", index=False)
    R["mean_excess"].to_csv(out / "mean_excess.csv", index=False)
    R["compare"].to_csv(out / "m0_vs_m1.csv", index=False)
    R["episodes"].to_csv(out / "episodes.csv", index=False)
    R["without_window"].to_csv(out / "without_densest_window.csv", index=False)
    pd.DataFrame({m: s for m, s in R["u"].items()}).to_csv(out / "std_residuals.csv")
    if "garch" in R:
        R["garch"].to_csv(out / "garch_params.csv")
    provenance.write(out / "run_info.json", provenance.run_info(R["df"], vars(a), {"p_used": R["p"]}))
    return h


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = compute(a)
    h = save(R, a, out)
    print(report.format_headline(h, "EVT validation: GPD tail of the standardised M0 and M1 residuals - headline numbers"))
    if a.report:
        print("\n" + "=" * 78 + "\n")
        print_report(R, a)
    print(f"\nAll tables saved in: {out}")
    return R


if __name__ == "__main__":
    main()

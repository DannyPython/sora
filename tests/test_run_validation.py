import pandas as pd
import pytest

import run_validation
from test_evt import check_headline_layout
from test_m1 import HAVE_DATA

needs_data = pytest.mark.skipif(not HAVE_DATA, reason="data CSVs not present")
SMALL = ["--sims", "2", "--B", "9", "--workers", "1", "--no-ecm-gate"]


@needs_data
def test_run_validation_prints_the_headline_layout_and_the_report_only_on_request(tmp_path, capsys):
    R = run_validation.main(SMALL + ["--out", str(tmp_path)])
    out = capsys.readouterr().out
    h = check_headline_layout(out, tmp_path, ["data", "fitted_m1", "spurious", "m0", "m0_break", "flags"])
    assert "Share of simulated datasets" not in out
    names = [d.name for d in R["dgps"]]
    assert all(f"[{n}]" in out for n in names) and len(names) == 6
    g = h[h["section"] == "m0_break"].set_index("metric")["value"]
    assert {"classical_f_pct", "bootstrap_f_true_break_pct", "cusum_pct", "fitted_c1_in_0_1_pct"} <= set(g.index)
    assert "bootstrap_f_true_break_pct" not in h[h["section"] == "spurious"]["metric"].tolist()
    assert "ecm_bootstrap_gate_pct" not in set(h["metric"])                               # --no-ecm-gate: not run, not listed
    pct = pd.to_numeric(h[h["metric"].str.endswith("_pct")]["value"])
    assert pct.between(0, 100).all()
    run_validation.main(SMALL + ["--report", "--out", str(tmp_path)])
    out2 = capsys.readouterr().out
    assert out2.index("headline numbers") < out2.index("Share of simulated datasets") < out2.index("All tables saved in:")


@needs_data
def test_progress_goes_to_stderr_and_stdout_keeps_the_headline_layout(tmp_path, capsys):
    run_validation.main(SMALL + ["--out", str(tmp_path)])
    cap = capsys.readouterr()
    assert "datasets (" in cap.err and "estimated" in cap.err and "100%" in cap.err and "remaining about" in cap.err
    assert "remaining about" not in cap.out and "Ctrl-C keeps" not in cap.out and "per dataset on one core" not in cap.out
    run_validation.main(SMALL + ["--quiet", "--out", str(tmp_path)])
    assert capsys.readouterr().err == ""
    assert not (tmp_path / run_validation.CHECKPOINT).exists()                                 # finished: no checkpoint left behind


@needs_data
def test_an_interrupted_run_prints_and_saves_partial_results_and_can_be_resumed(tmp_path, capsys):
    calls = {"n": 0}

    def stop_early(done, total):
        calls["n"] += 1
        if done == 9:
            raise KeyboardInterrupt
    a = run_validation.parse_args(SMALL + ["--quiet", "--out", str(tmp_path)])
    R = run_validation.compute(a, progress=stop_early)
    assert R["interrupted"] and R["completed"] == 9 and R["expected"] == 12
    run_validation.save(R, a, tmp_path)
    assert (tmp_path / run_validation.CHECKPOINT).exists() and len(pd.read_csv(tmp_path / run_validation.CHECKPOINT)) == 9
    h = pd.read_csv(tmp_path / "headline.csv").set_index("metric")["value"]
    assert h["partial_run"] in (True, "True") and int(h["datasets_completed"]) == 9
    R2 = run_validation.main(SMALL + ["--quiet", "--resume", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert R2["completed"] == 12 and not R2["interrupted"] and "PARTIAL" not in out
    assert not (tmp_path / run_validation.CHECKPOINT).exists()                                 # finished: checkpoint removed


@needs_data
def test_main_reports_a_partial_run_clearly(tmp_path, capsys, monkeypatch):
    real = run_validation.compute

    def interrupted(a, progress=None):
        return real(a, progress=lambda d, t: (_ for _ in ()).throw(KeyboardInterrupt) if d == 5 else None)
    monkeypatch.setattr(run_validation, "compute", interrupted)
    R = run_validation.main(SMALL + ["--quiet", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert R["interrupted"] and "(PARTIAL RUN)" in out and "Interrupted: 5 of 12 datasets" in out and "--resume" in out
    assert "All tables saved in:" in out.splitlines()[-1]

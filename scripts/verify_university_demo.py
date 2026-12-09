"""Independently recompute the university demo's statistical summaries."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

APP_ROOT = Path(__file__).resolve().parents[1]

def close(label: str, observed: float, expected: float, *, atol: float = 1e-12) -> dict[str, object]:
    if not np.isclose(observed, expected, atol=atol, rtol=1e-12):
        raise AssertionError(f"{label}: independent={observed!r}, persisted={expected!r}")
    return {"metric": label, "independent": float(observed), "persisted": float(expected), "match": True}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--dataset", type=Path, default=APP_ROOT / "data" / "demo_panel.csv")
    args = parser.parse_args()
    run_dir = args.session_dir.resolve()
    session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    dataset_bytes = args.dataset.resolve().read_bytes()
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()
    panel = pd.read_csv(args.dataset, parse_dates=["Date"])
    if dataset_hash != "d12b5f8ab83c85dac6ccceb8e780f62dcbf1dac328746747222ce15ac2ca6ac2":
        raise AssertionError("frozen dataset digest changed")
    experiments = session["experiments"]
    if len(experiments) != 4 or any(item["execution_status"] != "succeeded" for item in experiments):
        raise AssertionError("four successfully persisted experiments are required")
    if session["lifecycle_status"] != "stopped" or session["remaining_execution_budget"] != 1:
        raise AssertionError("expected explicit scientific stop with one execution slot remaining")

    grouped = []
    daily_rows = []
    for date, frame in panel.groupby("Date", sort=True):
        valid = frame[["momentum_5d", "future"]].dropna()
        if len(valid) >= 3 and valid.momentum_5d.nunique() > 1 and valid.future.nunique() > 1:
            pearson = float(valid.momentum_5d.corr(valid.future))
            rank = float(valid.momentum_5d.corr(valid.future, method="spearman"))
            daily_rows.append({"date": date, "ic": pearson, "rank_ic": rank, "observations": len(valid)})
            grouped.append((date, frame.loc[valid.index]))
    daily = pd.DataFrame(daily_rows)
    mean_ic, mean_rank = float(daily.ic.mean()), float(daily.rank_ic.mean())
    se = float(daily.ic.std(ddof=1) / np.sqrt(len(daily)))
    stats_step = next(value for key, value in experiments[0]["metrics"]["step_results"].items() if key.endswith("_statistics"))
    assoc_step = next(value for key, value in experiments[0]["metrics"]["step_results"].items() if key.endswith("_predictive_association"))
    checks = [
        close("mean Pearson IC", mean_ic, assoc_step["mean_ic"]),
        close("mean Rank IC", mean_rank, assoc_step["mean_rank_ic"]),
        close("Pearson IC standard error", se, stats_step["standard_error"]),
        close("Pearson IC t statistic", mean_ic / se, stats_step["t_statistic"]),
    ]
    if len(daily) != 145 or sum(row["observations"] for row in daily_rows) != 3480:
        raise AssertionError("initial association sample counts differ")

    rng = np.random.default_rng(42)
    observed = mean_ic
    null = np.empty(500)
    groups = [(frame.momentum_5d.to_numpy(dtype=float), frame.future.to_numpy(dtype=float)) for _, frame in grouped]
    for index in range(len(null)):
        stats = []
        for signal_values, target_values in groups:
            shuffled = rng.permutation(signal_values)
            x = shuffled - shuffled.mean()
            y = target_values - target_values.mean()
            stats.append(float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y))))
        null[index] = np.nanmean(stats)
    permutation_p = (1 + int(np.sum(np.abs(null) >= abs(observed)))) / (len(null) + 1)
    perm_step = next(value for value in experiments[1]["metrics"]["step_results"].values() if value.get("experiment_type") == "stats.permutation_test")
    checks.extend([close("permutation observed mean IC", observed, perm_step["observed_mean_ic"]),
                   close("two-sided within-date permutation p value", permutation_p, perm_step["permutation_p_value"]),
                   close("permutation null mean", float(null.mean()), perm_step["null_mean"]),
                   close("permutation null standard deviation", float(null.std(ddof=1)), perm_step["null_std"])])

    daily_by_group = []
    for (label, date), frame in panel.groupby(["volatility_state", "Date"], sort=True, dropna=False):
        valid = frame[["momentum_5d", "future"]].dropna()
        if len(valid) >= 3 and valid.momentum_5d.nunique() > 1 and valid.future.nunique() > 1:
            daily_by_group.append({"group": label, "date": date,
                                   "ic": valid.momentum_5d.corr(valid.future),
                                   "rank_ic": valid.momentum_5d.corr(valid.future, method="spearman"),
                                   "observations": len(valid)})
    subgroup = pd.DataFrame(daily_by_group).groupby("group", sort=True).agg(
        mean_ic=("ic", "mean"), mean_rank_ic=("rank_ic", "mean"),
        dates=("date", "nunique"), observations=("observations", "sum")).reset_index()
    runtime = json.loads((run_dir / "runtime_objects.json").read_text(encoding="utf-8"))
    saved_subgroup = next(row["all_rows"] for row in runtime["experiments"][2]["artifacts"]
                          if row.get("all_rows") and row["all_rows"] and "mean_ic" in row["all_rows"][0])
    expected_subgroup = pd.DataFrame(saved_subgroup).sort_values("group").reset_index(drop=True)
    actual_subgroup = subgroup.sort_values("group").reset_index(drop=True)
    for metric in ("mean_ic", "mean_rank_ic"):
        for index, row in actual_subgroup.iterrows():
            checks.append(close(f"volatility group {row['group']} {metric}", float(row[metric]), float(expected_subgroup.loc[index, metric])))

    reversal = -panel["return_3d"]
    by_date_reversal = []
    for date, frame in panel.assign(reversal=reversal).groupby("Date", sort=True):
        valid = frame[["momentum_5d", "reversal", "future"]].dropna()
        if len(valid) >= 3 and valid.momentum_5d.nunique() > 1 and valid.future.nunique() > 1:
            by_date_reversal.append((date, float(valid.momentum_5d.corr(valid.future)), float(valid.reversal.corr(valid.future))))
    paired = pd.DataFrame(by_date_reversal, columns=["date", "left", "right"])
    difference = paired.left - paired.right
    n = len(difference)
    max_lag = 5
    demeaned = difference.to_numpy() - difference.mean()
    lrv = float(np.dot(demeaned, demeaned) / n)
    for lag in range(1, max_lag + 1):
        lrv += 2 * (1 - lag / (max_lag + 1)) * float(np.dot(demeaned[lag:], demeaned[:-lag]) / n)
    hac_se = float(np.sqrt(max(0.0, lrv) / n))
    t_stat = float(difference.mean() / hac_se)
    paired_p = float(2 * norm.sf(abs(t_stat)))
    z = float(norm.ppf(0.975))
    comparison = next(value["comparison"] for value in experiments[3]["metrics"]["step_results"].values() if "comparison" in value)
    checks.extend([close("paired common dates", n, comparison["n_common_dates"]),
                   close("momentum minus reversal mean IC", float(difference.mean()), comparison["mean_ic_difference"]),
                   close("paired HAC standard error", hac_se, comparison["hac_standard_error"]),
                   close("paired two-sided normal p value", paired_p, comparison["p_value_two_sided"]),
                   close("paired confidence interval lower", float(difference.mean() - z * hac_se), comparison["confidence_interval_lower"]),
                   close("paired confidence interval upper", float(difference.mean() + z * hac_se), comparison["confidence_interval_upper"])])

    report = {"dataset_sha256": dataset_hash, "rows": len(panel), "dates": panel.Date.nunique(),
              "entities": panel.Symbol.nunique(), "session_id": session["research_session_id"],
              "experiments": 4, "evidence_records": len(session["evidence"]),
              "interpretations": len(session["scientific_interpretations"]),
              "accepted_strategy_decisions": len([x for x in session["decisions"] if x["origin"] == "interpretation" and x["status"] == "accepted"]),
              "final_stopping_reason": session.get("stopping_reason"), "budget_remaining": session["remaining_execution_budget"],
              "checks": checks, "all_checks_passed": True}
    (run_dir / "independent_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (run_dir / "independent_verification.md").write_text(
        "# Independent numerical verification\n\nAll displayed comparisons were recomputed from the frozen CSV using pandas, NumPy and SciPy, then compared with persisted session metrics.\n\n" +
        "| Metric | Independent value | Persisted value | Match |\n|---|---:|---:|---|\n" +
        "\n".join(f"| {item['metric']} | {item['independent']:.12g} | {item['persisted']:.12g} | yes |" for item in checks) +
        f"\n\nDataset SHA-256: `{dataset_hash}`. Sample: {len(panel)} rows, {panel.Date.nunique()} dates, {panel.Symbol.nunique()} entities.\n",
        encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

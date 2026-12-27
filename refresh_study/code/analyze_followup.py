"""Validate and summarize the frozen follow-up; no policy/seed selection.

Intervals describe reward randomness on the fixed suite. The sole primary
comparison is refresh minus parallel at T=1e6. Subgroup intervals are descriptive.
"""

from pathlib import Path
import dataclasses, json, math, sys
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT.parent
sys.path.insert(0, str(SUPP / "policy_comparison/code"))
from experiment_common import independent
from component_recognition import recognize

LABEL = {
    "parallel": "Parallel (practical)",
    "refresh": "Parallel + three refreshes",
    "greedy": "KL-greedy",
    "flag": "KL-greedy + structural cache",
}


def estimate(values):
    a = np.asarray(list(values), dtype=float)
    if len(a) < 2:
        raise ValueError("At least two seed-level values are required")
    half = float(student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a)))
    return float(a.mean()), half


def main():
    cfg = json.loads((ROOT / "results/protocol.json").read_text())
    idx = json.loads((ROOT / "results/run_index.json").read_text())
    expected = {
        (f["name"], s, p) for f in cfg["fixtures"] for s in cfg["seeds"] for p in cfg["policies"]
    }
    keys = {(x["fixture"], x["seed"], x["policy"]) for x in idx}
    if keys != expected or len(keys) != len(idx):
        raise RuntimeError("Missing, duplicate, or unexpected run keys")
    fs = {f["name"]: f for f in cfg["fixtures"]}
    recognition = {}
    for f in cfg["fixtures"]:
        result = recognize(
            f["d"], f["r"], 8, lambda m: independent(f, [i for i in range(f["d"]) if m >> i & 1])
        )
        recognition[f["name"]] = dataclasses.asdict(result)
        if result.success:
            raise RuntimeError("A purported connected holdout was identified by cap eight")
    (ROOT / "results/common_recognition.json").write_text(json.dumps(recognition, indent=2) + "\n")
    snapshots = []
    terminals = []
    arm_rates = []
    raw_by_key = {}
    max_error = 0.0
    for item in idx:
        raw = json.loads((ROOT / item["raw"]).read_text())
        f = fs[item["fixture"]]
        if raw["T"] != cfg["horizon"] or not raw["all_actions_feasible"]:
            raise RuntimeError("Incomplete/infeasible run")
        if [s["t"] for s in raw["snapshots"]] != cfg["checkpoints"]:
            raise RuntimeError("Unexpected checkpoints")
        raw_by_key[(item["fixture"], item["seed"], item["policy"])] = raw
        for snap in raw["snapshots"]:
            N = np.asarray(snap["N"], dtype=np.int64)
            S = np.asarray(snap["S"], dtype=np.int64)
            if (
                N.shape != (f["d"],)
                or N.sum() != f["r"] * snap["t"]
                or np.any(S < 0)
                or np.any(S > N)
            ):
                raise RuntimeError("Count invariant failed")
            if sum(snap["phase_rounds"]) != snap["t"]:
                raise RuntimeError("Phase accounting failed")
            recomputed = snap["t"] * f["benchmark"]["optimal_reward"] - float(N @ np.array(f["mu"]))
            err = abs(recomputed - snap["regret"])
            max_error = max(max_error, err)
            if err > 5e-8 or abs(sum(snap["phase_regret"]) - snap["regret"]) > 5e-8:
                raise RuntimeError(("Regret identity", err))
            row = {
                k: item[k]
                for k in ["fixture", "family", "d", "r", "topology", "gap", "seed", "policy"]
            }
            row.update({k: v for k, v in snap.items() if not isinstance(v, (list, dict))})
            row["C_star"] = f["benchmark"]["C_star"]
            row["normalized_regret"] = snap["regret"] / (row["C_star"] * math.log(snap["t"]))
            row["common_queries"] = recognition[f["name"]]["calls"] + snap["dominance16_queries"]
            row["thresholds_correct"] = (
                bool(snap["basis_optimal"] and snap["partner_max_error"] <= 1e-12)
                if item["policy"] in ("parallel", "refresh")
                else None
            )
            snapshots.append(row)
            if snap["t"] == cfg["horizon"]:
                terminals.append(row)
        lo = next(s for s in raw["snapshots"] if s["t"] == 500000)
        hi = raw["snapshots"][-1]
        for arm in f["benchmark"]["outside"]:
            i = arm["i"]
            rate = dict(
                fixture=item["fixture"],
                family=item["family"],
                seed=item["seed"],
                policy=item["policy"],
                i=i,
                N=hi["N"][i],
                N_half=lo["N"][i],
                I=arm["I"],
                gap=arm["gap"],
                total_ratio=hi["N"][i] * arm["I"] / math.log(hi["t"]),
                late_ratio=(hi["N"][i] - lo["N"][i]) * arm["I"] / math.log(hi["t"] / lo["t"]),
            )
            arm_rates.append(rate)
    parity = []
    for f in cfg["fixtures"]:
        for seed in cfg["seeds"]:
            p = raw_by_key[(f["name"], seed, "parallel")]
            r = raw_by_key[(f["name"], seed, "refresh")]
            for time0 in [2048, 8192]:
                a = next(x for x in p["snapshots"] if x["t"] == time0)
                b = next(x for x in r["snapshots"] if x["t"] == time0)
                for field in [
                    "N",
                    "S",
                    "hash",
                    "sigma",
                    "partner",
                    "regret",
                    "queries",
                    "dominance16_queries",
                ]:
                    if a[field] != b[field]:
                        raise RuntimeError(
                            ("Different pre-intervention histories", f["name"], seed, time0, field)
                        )
            a = raw_by_key[(f["name"], seed, "greedy")]
            b = raw_by_key[(f["name"], seed, "flag")]
            for ca, cb in zip(a["snapshots"], b["snapshots"]):
                for field in ["N", "S", "hash", "regret"]:
                    if ca[field] != cb[field]:
                        raise RuntimeError(
                            ("Greedy cache changes the trajectory", f["name"], seed, field)
                        )
            if r["snapshots"][-1]["refreshes"] != 3:
                raise RuntimeError("A planned refresh was omitted")
            parity.append(
                dict(fixture=f["name"], seed=seed, shared_prefix=True, greedy_parity=True)
            )
    validation = dict(
        complete=True,
        trajectories=len(idx),
        reward_rounds=len(idx) * cfg["horizon"],
        snapshots=len(snapshots),
        maximum_regret_identity_error=max_error,
        greedy_pairs_identical=len(parity),
        shared_prefix_pairs_identical=len(parity),
        all_refresh_runs_execute_three_refreshes=True,
        all_actions_feasible=True,
        all_16_structures_fail_common_cap_eight=True,
    )
    (ROOT / "results/validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    pd.DataFrame(snapshots).to_csv(ROOT / "results/checkpoints.csv", index=False)
    df = pd.DataFrame(terminals)
    df.to_csv(ROOT / "results/terminal_runs.csv", index=False)
    rates = pd.DataFrame(arm_rates)
    rates.to_csv(ROOT / "results/arm_sampling_rates.csv", index=False)
    summaries = []
    paired = []
    groups = (
        [("all", df)]
        + [(f"d{d}", df[df.d == d]) for d in [16, 32]]
        + [(fam, df[df.family == fam]) for fam in ["graphic", "binary_linear"]]
        + [(f"gap{g}", df[df.gap == g]) for g in [0.01, 0.05]]
    )
    metrics = ["regret", "queries", "dominance16_queries", "common_queries", "normalized_regret"]
    for group, data in groups:
        for policy, part in data.groupby("policy", sort=False):
            row = dict(group=group, policy=policy, runs=len(part), seeds=part.seed.nunique())
            agg = part.groupby("seed")[metrics].mean()
            for metric in metrics:
                row[metric], row[metric + "_ci"] = estimate(agg[metric])
            if policy in ("parallel", "refresh"):
                row.update(
                    correct_certificates=int(part.mean_certificate_correct.sum()),
                    optimal_bases=int(part.basis_optimal.sum()),
                    correct_thresholds=int(part.thresholds_correct.sum()),
                    active_repairs=int(part.active_repair.sum()),
                    repairs_started=int(part.repairs_started.sum()),
                    repairs_completed=int(part.repairs_completed.sum()),
                    interrupted_repairs=int(part.interrupted_repairs.sum()),
                )
            summaries.append(row)
        for left, right in [
            ("refresh", "parallel"),
            ("refresh", "greedy"),
            ("parallel", "greedy"),
            ("refresh", "flag"),
        ]:
            a = data[data.policy == left].set_index(["fixture", "seed"])
            b = data[data.policy == right].set_index(["fixture", "seed"])
            delta = a[metrics] - b[metrics]
            row = dict(group=group, left=left, right=right)
            for metric in metrics:
                row[metric], row[metric + "_ci"] = estimate(delta.groupby("seed")[metric].mean())
            row["regret_percent"] = 100 * (a.regret.mean() / b.regret.mean() - 1)
            paired.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(ROOT / "results/summary.csv", index=False)
    pair = pd.DataFrame(paired)
    pair.to_csv(ROOT / "results/paired.csv", index=False)
    curve = []
    for (policy, t), part in pd.DataFrame(snapshots).groupby(["policy", "t"]):
        row = dict(policy=policy, t=t)
        for metric in ["regret", "common_queries", "normalized_regret"]:
            row[metric], row[metric + "_ci"] = estimate(part.groupby("seed")[metric].mean())
        curve.append(row)
    pd.DataFrame(curve).to_csv(ROOT / "results/curves.csv", index=False)
    byfixture = []
    for (fixture, policy), part in df.groupby(["fixture", "policy"]):
        row = dict(fixture=fixture, policy=policy)
        for m in metrics:
            row[m], row[m + "_ci"] = estimate(part[m])
        byfixture.append(row)
    pd.DataFrame(byfixture).to_csv(ROOT / "results/per_instance.csv", index=False)
    # Late-window ratios are diagnostics, not a test of an asymptotic theorem.
    rate_summary = []
    for policy, part in rates.groupby("policy"):
        row = dict(
            policy=policy,
            arm_records=len(part),
            zero_late_fraction=float((part.N == part.N_half).mean()),
        )
        # Equal fixture weight, then equal seed weight; arm counts vary with d.
        for metric in ["total_ratio", "late_ratio"]:
            ave = part.groupby(["fixture", "seed"])[metric].mean().groupby("seed").mean()
            row[metric], row[metric + "_ci"] = estimate(ave)
        rate_summary.append(row)
    pd.DataFrame(rate_summary).to_csv(ROOT / "results/rate_summary.csv", index=False)
    joint = []
    cross = []
    for group in ["all", "graphic", "binary_linear"]:
        s = summary[summary.group == group].set_index("policy")
        for p in ["parallel", "refresh"]:
            for b in ["greedy", "flag"]:
                dr = float(s.loc[p, "regret"] - s.loc[b, "regret"])
                dq = float(s.loc[b, "common_queries"] - s.loc[p, "common_queries"])
                cross.append(
                    dict(
                        group=group,
                        policy=p,
                        baseline=b,
                        regret_premium=dr,
                        queries_saved=dq,
                        break_even_lambda=(dr / dq if dq > 0 else None),
                    )
                )
    pd.DataFrame(cross).to_csv(ROOT / "results/break_even.csv", index=False)
    for lam in [0, 0.001, 0.01, 0.1, 1.0]:
        for policy, part in df.groupby("policy"):
            val = (
                part.assign(objective=part.regret + lam * part.common_queries)
                .groupby("seed")
                .objective.mean()
            )
            m, c = estimate(val)
            joint.append(dict(lambda_cost=lam, policy=policy, objective=m, objective_ci=c))
    pd.DataFrame(joint).to_csv(ROOT / "results/joint_cost.csv", index=False)
    # Insertable LaTeX rows, generated from the validated records.
    tex = []
    for _, s in summary[summary.group == "all"].iterrows():
        cert = (
            "---"
            if s.policy not in ("parallel", "refresh")
            else f"{int(s.correct_certificates)}/{int(s.runs)}"
        )
        thresh = (
            "---"
            if s.policy not in ("parallel", "refresh")
            else f"{int(s.correct_thresholds)}/{int(s.runs)}"
        )
        tex.append(
            f"{LABEL[s.policy]} & ${s.regret:,.0f}\\pm{s.regret_ci:,.0f}$ & ${s.common_queries:,.0f}\\pm{s.common_queries_ci:,.0f}$ & {cert} & {thresh} \\\\"
        )
    (ROOT / "results/followup_rows.tex").write_text("\n".join(tex) + "\n")
    print(summary[summary.group == "all"].to_string(index=False))
    print("\nPAIRED\n", pair[pair.group == "all"].to_string(index=False))
    print("\nRATE\n", pd.DataFrame(rate_summary).to_string(index=False))
    print("\nVALIDATION\n", json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()

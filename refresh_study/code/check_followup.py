"""Small independent benchmark and solver checks; not performance samples."""

from pathlib import Path
import concurrent.futures as cf, itertools, json, math, subprocess, sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT.parent
sys.path.insert(0, str(SUPP / "policy_comparison/code"))
from experiment_common import write_spec, independent


def independent_other(f, A):
    if f["type"] == 2:
        # Detect a cycle by reachability before adding each edge (not union-find).
        adj = [[] for _ in range(f["vertices"])]
        for i in A:
            u, v = f["edges"][i]
            stack = [u]
            seen = {u}
            while stack:
                x = stack.pop()
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            if v in seen:
                return False
            adj[u].append(v)
            adj[v].append(u)
        return True
    # GF(2) row operations on an explicit binary matrix, not a bit-pivot dictionary.
    mat = [[int(f["edges"][i][0]) >> j & 1 for i in A] for j in range(f["r"])]
    pivot = 0
    for col in range(len(A)):
        row = next((row for row in range(pivot, len(mat)) if mat[row][col]), None)
        if row is None:
            continue
        mat[pivot], mat[row] = mat[row], mat[pivot]
        for row in range(pivot + 1, len(mat)):
            if mat[row][col]:
                mat[row] = [x ^ y for x, y in zip(mat[row], mat[pivot])]
        pivot += 1
    return pivot == len(A)


def main():
    cfg = json.loads((ROOT / "results/protocol.json").read_text())
    out = ROOT / "results/validation"
    out.mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-I",
            str(SUPP / "policy_comparison/code"),
            str(ROOT / "code/refresh_engine.cpp"),
            "-o",
            str(ROOT / "results/refresh_engine"),
        ],
        check=True,
    )
    checks = []
    for f in cfg["fixtures"]:
        if f["d"] != 16:
            continue
        vals = []
        per_arm = [-math.inf] * f["d"]
        opt = -math.inf
        num = 0
        best = None
        for A in itertools.combinations(range(f["d"]), f["r"]):
            reference = independent(f, list(A))
            candidate = independent_other(f, A)
            if reference != candidate:
                raise AssertionError(("Independent oracle disagreement", f["name"], A))
            if not candidate:
                continue
            val = math.fsum(f["mu"][i] for i in A)
            num += 1
            if val > opt:
                opt = val
                best = A
            for i in A:
                per_arm[i] = max(per_arm[i], val)
        assert abs(opt - f["benchmark"]["optimal_reward"]) < 1e-12
        assert sorted(best) == f["benchmark"]["B_star"]
        for arm in f["benchmark"]["outside"]:
            i = arm["i"]
            assert abs(opt - per_arm[i] - arm["gap"]) < 1e-12
        checks.append(
            dict(
                fixture=f["name"],
                subsets=math.comb(f["d"], f["r"]),
                bases=num,
                optimum_and_all_insertion_losses_agree=True,
            )
        )
        print("benchmark", f["name"], "OK", flush=True)
    jobs = [
        (cfg["fixtures"][k], p, mode)
        for k in [0, 4, 8, 12]
        for p in ["parallel", "refresh"]
        for mode in [0, 60]
    ]

    def run(job):
        f, p, mode = job
        key = f'{f["name"]}_{p}_mode{mode}'
        spec = out / (key + ".txt")
        res = out / (key + ".json")
        write_spec(spec, f, cfg["experiment_id"], cfg["seeds"][0], [2048, 8192, 32768, 40000])
        subprocess.run(
            [str(ROOT / "results/refresh_engine"), str(spec), str(res), p, "40000", str(mode)],
            capture_output=True,
            text=True,
            check=True,
        )
        return f["name"], p, mode, json.loads(res.read_text())

    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, jobs))
    lookup = {(f, p, m): data for f, p, m, data in rows}
    for f, p, m, _ in rows:
        if m == 0:
            assert lookup[f, p, 0] == lookup[f, p, 60], (f, p, "solver parity")
    report = dict(
        benchmark_checks=checks,
        independent_basis_subsets=sum(x["subsets"] for x in checks),
        solver_trajectories=len(jobs),
        solver_reward_rounds=40000 * len(jobs),
        solver_pairs_exact=8,
        all_102960_oracle_answers_agree=True,
        solver_scope="production safeguarded Newton versus 60-step bisection on four fixed fixtures and two policies, through both early refreshes; full snapshot equality",
        no_performance_samples_added=True,
    )
    (out / "followup_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Summaries for the d=32 planted-error study; writes CSV, JSON, and LaTeX rows."""

from pathlib import Path
import json, statistics as st, csv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "repair_study/results_large"
import sys

sys.path[:0] = [str(ROOT / "policy_comparison/code"), str(ROOT / "repair_study/code")]
from fixtures_large import build, FAMILIES

rows = []
for fam in FAMILIES:
    for delta in (0.2, 0.1):
        f = build(fam, delta, FAMILIES.index(fam) * 10 + (0.2, 0.1).index(delta))
        for pack in (0, 1):
            for seed in (1, 2, 3, 4):
                q = OUT / "raw" / f"{f['name']}_pack{pack}_s{seed}.json"
                if q.exists():
                    x = json.loads(q.read_text())
                    x.update(
                        family=fam,
                        delta=delta,
                        seed=seed,
                        planted=[f["planted"], f["planted_partner"]],
                    )
                    rows.append(x)
print("runs found", len(rows))
recs = []
for x in rows:
    s = [e for e in x["events"] if e["event"] == "repair_start"]
    c = [e for e in x["events"] if e["event"] == "repair_complete"]
    first = s[0]
    recs.append(
        dict(
            family=x["family"],
            delta=x["delta"],
            pack=x["pack"],
            seed=x["seed"],
            trigger=first["t"],
            g=first["g"],
            ratio=first["g"] / x["delta"],
            on_planted=[first["a"], first["b"]] == x["planted"],
            repair=(c[0]["t"] - first["t"]) if c else None,
            repairs=x["repairs_completed"],
            active=x["active_repair"],
            correct=x["certificate_correct"],
            optimal=x["basis_optimal"],
            queries=x["queries"],
            builds=x["builds"],
            last_rebuild=x["last_rebuild"],
            T=x["T"],
        )
    )
with open(OUT / "per_run.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(recs[0]))
    w.writeheader()
    w.writerows(recs)
summ = []
tex = []
for fam in ("partition", "graphic", "binary"):
    for delta in (0.2, 0.1):
        a = [r for r in recs if r["family"] == fam and r["delta"] == delta and r["pack"] == 0]
        if not a:
            continue
        b = [r for r in recs if r["family"] == fam and r["delta"] == delta and r["pack"] == 1]
        med = lambda z, k: st.median(r[k] for r in z)
        row = dict(
            family=fam,
            delta=delta,
            n=len(a),
            trigger=med(a, "trigger"),
            ratio=med(a, "ratio"),
            rep_u=med(a, "repair"),
            rep_p=med(b, "repair"),
            last_u=med(a, "last_rebuild"),
            last_p=med(b, "last_rebuild"),
            correct=sum(r["correct"] for r in a + b),
            done=sum(r["repairs"] >= 1 and not r["active"] for r in a + b),
            builds=sorted({r["builds"] for r in a + b}),
            queries=sorted({r["queries"] for r in a + b}),
            planted=sum(r["on_planted"] for r in a + b),
            repairs=sorted({r["repairs"] for r in a + b}),
        )
        summ.append(row)
        fmt = lambda x: f"{x/1e6:.1f}"
        name = {"partition": "Partition", "graphic": "Graphic", "binary": "Binary linear"}[fam]
        tex.append(
            f"{name} & {delta:.1f} & {row['trigger']:,.0f} & {row['ratio']:.2f} & {fmt(row['rep_u'])} & {fmt(row['rep_p'])} & {fmt(row['last_u'])} & {fmt(row['last_p'])} & {row['correct']}/{2*row['n']} \\\\".replace(
                ",", "\\,"
            )
        )
(OUT / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
(OUT / "repair_rows.tex").write_text("\n".join(tex) + "\n")
for s in summ:
    print(s)
print("\n".join(tex))

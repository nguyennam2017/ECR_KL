"""Summaries for the repair-timing study; writes CSV and LaTeX rows."""

from pathlib import Path
import json, math, statistics as st, csv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "repair_study/results"
rows = json.loads((OUT / "runs.json").read_text())


def ev(x, name):
    return [e for e in x["events"] if e["event"] == name]


recs = []
for x in rows:
    d = x["d"]
    r = d // 2
    v = r + 1
    s = ev(x, "repair_start")
    c = ev(x, "repair_complete")
    assert x["repairs_started"] >= 1
    first = s[0]
    hsig = 2 if x["pack"] else v
    length = (c[0]["t"] - first["t"]) if c else None
    pred = hsig * first["cap"]
    assert length is None or length == pred, (length, pred)
    recs.append(
        dict(
            d=d,
            delta=x["delta"],
            pack=x["pack"],
            seed=x["seed"],
            trigger=first["t"],
            g=first["g"],
            ratio=first["g"] / x["delta"],
            cap=first["cap"],
            repair=length,
            repairs=x["repairs_completed"],
            active=x["active_repair"],
            correct=x["certificate_correct"],
            optimal=x["basis_optimal"],
            queries=x["queries"],
            builds=x["builds"],
            last_rebuild=x["last_rebuild"],
            T=x["T"],
            pair=(first["a"], first["b"]),
        )
    )
with open(OUT / "per_run.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(recs[0]))
    w.writeheader()
    w.writerows(recs)
summ = []
tex = []
for d in (4, 8, 16):
    for delta in (0.2, 0.1, 0.05):
        g = {
            p: [r for r in recs if r["d"] == d and r["delta"] == delta and r["pack"] == p]
            for p in (0, 1)
        }
        a, b = g[0], g[1]
        med = lambda z, k: st.median(r[k] for r in z)
        row = dict(
            d=d,
            delta=delta,
            n=len(a),
            trigger=med(a, "trigger"),
            ratio=med(a, "ratio"),
            rep_u=med(a, "repair"),
            rep_p=med(b, "repair"),
            stab_u=med(a, "last_rebuild"),
            stab_p=med(b, "last_rebuild"),
            done=sum(r["repairs"] >= 1 and not r["active"] for r in a + b),
            correct=sum(r["correct"] for r in a + b),
            builds=sorted({r["builds"] for r in a + b}),
            queries=sorted({r["queries"] for r in a + b}),
            pair_ok=all(r["pair"] == (d // 2, 0) for r in a + b),
        )
        summ.append(row)
        fmt = lambda x: f"{x/1e6:.2f}"
        tex.append(
            f"{d} & {delta:.2f} & {row['trigger']:,.0f} & {row['ratio']:.2f} & {fmt(row['rep_u'])} & {fmt(row['rep_p'])} & {fmt(row['stab_u'])} & {fmt(row['stab_p'])} & {row['correct']}/{2*row['n']} \\\\".replace(
                ",", "\\,"
            )
        )
(OUT / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
(OUT / "repair_rows.tex").write_text("\n".join(tex) + "\n")
for s in summ:
    print(s)
print("\n".join(tex))

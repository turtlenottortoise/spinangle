"""Analyze cpu_lrfree_bench_raw.json (+ cpu_sfsphere_probe_raw.json if present).
Anytime score = mean_k log(test loss at checkpoint k). Tuned families get their best grid point per regime
(chosen on the same seeds -> optimistic for tuned methods). Geo and Prodigy are run untuned."""
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parent.parent
CK = ("100", "250", "500", "1000", "2000")

res = [json.loads(l) for l in open(ROOT / "results" / "cpu_lrfree_bench_raw.jsonl") if l.strip()]


def fam(o, kw):
    if o == "sf":
        return "sf_" + kw["base"]
    if o == "prodigy":
        return "prodigy_ldz" if kw.get("decay") else "prodigy"
    return o


def lab(o, kw):
    return fam(o, kw) + ("" if "lr" not in kw else f"@{kw['lr']}")


tab = defaultdict(dict)  # (model,c) -> label -> seed -> logloss vector
for r in res:
    m, c, s, o, kw = r["job"]
    v = np.log([r["snaps"].get(k, r["snaps"].get(int(k), np.nan)) if isinstance(r["snaps"], dict) else np.nan for k in CK])
    tab[(m, c)].setdefault(lab(o, kw), {})[s] = v

out = {}
for reg, d in sorted(tab.items()):
    if "geo" not in d or len(d) < 20:
        print(f"skip {reg}: incomplete"); continue
    seeds = sorted(next(iter(d.values())).keys())
    M = {l: np.array([d[l].get(s, np.full(5, np.nan)) for s in seeds]) for l in d}
    any_ = {l: np.where(np.isfinite(x).all(1), x.mean(1), np.inf) for l, x in M.items()}
    fams = defaultdict(list)
    for l in M:
        fams[l.split("@")[0]].append(l)
    best = {f: min(ls, key=lambda l: np.median(any_[l])) for f, ls in fams.items()}
    spread = {f: float(np.exp(max(np.median(any_[l]) for l in ls) - min(np.median(any_[l]) for l in ls)))
              for f, ls in fams.items() if len(ls) > 1}
    print(f"\n=== {reg[0]} c={reg[1]}  (n={len(seeds)} seeds)  geometric-mean test loss per checkpoint")
    print(f"{'method':22s}" + "".join(f"{k:>10s}" for k in CK) + f"{'anytime':>10s}{'geo wins':>10s}")
    rows = {}
    for f in sorted(best, key=lambda f: np.median(any_[best[f]])):
        l = best[f]; x = M[l]
        gm = np.exp(np.nanmean(x, 0))
        wins = int((any_["geo"] < any_[l]).sum()) if f != "geo" else -1
        fin = int((M["geo"][:, -1] < x[:, -1]).sum()) if f != "geo" else -1
        rows[l] = dict(gm=gm.tolist(), anytime=float(np.exp(np.median(any_[l]))), geo_wins_anytime=wins, geo_wins_final=fin)
        print(f"{l:22s}" + "".join(f"{g:10.2e}" for g in gm) + f"{np.exp(np.median(any_[l])):10.2e}"
              + (f"{wins:>5d}/{len(seeds)} f{fin}/{len(seeds)}" if wins >= 0 else ""))
    print("LR-grid sensitivity (worst/best anytime loss ratio):", {f: round(v, 2) for f, v in spread.items()})
    out[f"{reg[0]}_c{reg[1]}"] = dict(rows=rows, lr_sensitivity=spread)
json.dump(out, open(ROOT / "results" / "cpu_lrfree_bench_summary.json", "w"), indent=1)

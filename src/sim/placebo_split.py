"""Exploratory: which part of the rule (skew or widen) drives the placebo effect?
  python -m src.sim.placebo_split --selftest | python -m src.sim.placebo_split [--v3-only]
"""
import os, sys, tempfile
import numpy as np
import yaml
from src.common import days_for
from src.sim.queue import load
from src.sim.v2 import sim_h
from src.sim.v3 import detect_tick, NOTIONAL, SYMS, CFG_SIM
from src.sim.robust3 import thinned_baseline, make_synth, SIX, NSEED_P

OUT = "results/placebo_split.txt"
VARIANTS = {"skew1_widen2": (1, 2), "skew_only": (1, 0), "widen_only": (0, 2)}
SHIFTS_H = (3, 6, 9, 12, 15, 18)

def day_agg(sym, day, tick, p):
    data = load(day, sym)
    mid = (data[0] + data[1]) / 2
    size = NOTIONAL / float(mid.mean())
    nt = size * float(mid.mean())
    inv, qmax = float(p["inv_skew_bps"]), int(p["qmax"])
    fv = sim_h(*data, 0.0, 0.0, 0.0, inv, 0.0, size, qmax, tick, 1.0, 0)[1]
    def agg(d, skew, widen):
        pc, fc = sim_h(*d, 0.0, widen, skew, inv, 0.0, size, qmax, tick, 1.0, 0)
        keep = min(1.0, fc.sum() / fv.sum()) if fv.sum() > 0 else 1.0
        pm, fm = thinned_baseline(d, size, tick, p, keep, NSEED_P)
        return np.array([pc.sum(), fc.sum() * nt, pm.sum(), fm.sum() * nt])
    out = {}
    for name, (skew, widen) in VARIANTS.items():
        shifted = []
        for h in SHIFTS_H:
            d = list(data)
            d[4] = np.roll(data[4], h * 3600)
            shifted.append(agg(tuple(d), skew, widen))
        out[name] = (agg(data, skew, widen), np.mean(shifted, axis=0))
    return out

def ratio(a):
    return (a[0] / a[1] - a[2] / a[3]) * 1e4

def summarise(parts, B=5000):
    """parts: one (days, 2, 4) array per asset; same day index resampled jointly."""
    n = min(len(x) for x in parts)
    tot = sum(x[:n] for x in parts)
    def stats(idx):
        s = tot[idx].sum(axis=0)
        r, q = ratio(s[0]), ratio(s[1])
        return np.array([r, q, r - q])
    rng = np.random.default_rng(0)
    boot = np.array([stats(rng.integers(0, n, n)) for _ in range(B)])
    return stats(np.arange(n)), np.percentile(boot, [2.5, 97.5], axis=0)

def run(days_by_sym, groups):
    p = yaml.safe_load(open(CFG_SIM))
    R = {}
    for s, days in days_by_sym.items():
        if not days:
            sys.exit(f"no data for {s}: check data/parquet")
        tick = detect_tick(days[0], s)
        R[s] = []
        for d in days:
            R[s].append(day_agg(s, d, tick, p))
            print(s, d, flush=True)
    lines = ["EXPLORATORY: bps per fill vs fill-matched thinned vanilla [95% day-bootstrap CI]"]
    for g, syms in groups.items():
        for v in VARIANTS:
            parts = [np.array([np.stack(day[v]) for day in R[s]]) for s in syms]
            est, ci = summarise(parts)
            cells = "  ".join(f"{k} {est[i]:+.3f} [{ci[0][i]:+.3f}, {ci[1][i]:+.3f}]"
                              for i, k in enumerate(("real", "placebo", "real-placebo")))
            lines.append(f"{g:10s} {v:13s} {cells}")
    return "\n".join(lines) + "\n"

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        with tempfile.TemporaryDirectory() as td:
            make_synth(td)
            cwd = os.getcwd()
            os.chdir(td)
            try:
                days = ["2025-01-01", "2025-02-01", "2025-03-01"]
                print(run({"TESTUSDT": days}, {"TEST": ["TESTUSDT"]}))
                print("selftest OK")
            finally:
                os.chdir(cwd)
        sys.exit(0)
    if os.path.exists(OUT):
        sys.exit(f"already done: {OUT}")
    cfg = yaml.safe_load(open("configs/v3_days.yaml"))
    syms = SYMS if "--v3-only" in sys.argv else SIX
    days = {s: [str(d) for d in cfg[s]] if s in SYMS else days_for(s) for s in syms}
    groups = {s: [s] for s in syms}
    groups["v3_pooled"] = list(SYMS)
    text = run(days, groups)
    print(text)
    open(OUT, "w").write(text)

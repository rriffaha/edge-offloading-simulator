"""Live demo: run the simulator on the primary scenario and print a results table.
Aging GPU, moderate network, background load 0.05 jobs/ms, demand multiplier 1.0, 60 fps (deadline 16.67 ms).
Usage:  python demo.py          (about 10 seconds)"""
import time, numpy as np
from tm_run import episode
from tm_params import EVAL_SEEDS
SEEDS = EVAL_SEEDS          # the ten evaluation seeds used in the report
METHODS = [("local", "Always local"), ("edge", "Always edge"), ("pi1", "Local-first rule (pi1)"), ("minpred", "Min-predicted-time")]
print("Scenario: aging client GPU | moderate network | background 0.05 jobs/ms | 60 fps, deadline 16.67 ms")
print("Seeds:", SEEDS[0], "to", SEEDS[-1], "| 3,600 frames per run | every method sees identical traffic\n")
print(f"{'Method':<26}{'Missed deadlines':>18}{'Edge GPU ms/frame':>20}{'Sent to edge':>15}")
for m, name in METHODS:
    t0 = time.time()
    r = [episode(s, "aging", "moderate", m) for s in SEEDS]
    dmr = np.array([x["dmr"] for x in r]) * 100
    ems = np.array([x["edge_ms_per_arr"] for x in r])
    orr = np.array([x["orr"] for x in r]) * 100
    print(f"{name:<26}{dmr.mean():>16.1f} %{ems.mean():>20.2f}{orr.mean():>13.1f} %   ({time.time()-t0:.0f}s)")
print("\nMissed deadlines = frames not finished within 16.67 ms (late, dropped or never finished). Lower is better.")
print("Edge GPU ms/frame = shared-server time each frame uses (the cost to the provider).")

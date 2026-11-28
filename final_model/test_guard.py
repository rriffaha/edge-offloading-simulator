"""Unit test: the incumbent guard must reject an edge insertion that would delay a reserved incumbent past its deadline.
Construction (moderate network, D = 3 frames): job 10 uploads a very large payload (arrives late at the edge); job 11
is a large pass that keeps the GPU busy, so job 12 (small, quick upload) would reach the edge ahead of job 10 and
delay it past its deadline. With the guard job 12 is refused and the incumbent finishes on time."""
import numpy as np
from tm_sim import Sim, make_trace
from tm_params import NETS

def build():
    tr = make_trace(101, "const", 1.0, 0.0)
    tr.W[:] = 8.0
    tr.X[:] = 20.0
    tr.X[10] = 700.0          # incumbent: 35 ms upload at 20 kB/ms
    tr.W[11] = 60.0           # candidate: 20 ms of edge service
    tr.eta[:] = 0.0; tr.u[:] = 1.0; tr.xiL[:] = 0.0; tr.xiE[:] = 0.0
    return tr

res = {}
for guard in (True, False):
    s = Sim(build(), "aging", NETS["moderate"], "edge", guard=guard, Dmult=3.0)
    s.run()
    res[guard] = (int(s.route[12]), int(s.out[10]), s.guard_rej)
    print("guard", guard, "-> route of job 12, outcome of incumbent job 10 (0 = on time), guard rejections:", res[guard])
assert res[True][2] >= 1 and res[True][0] == 0, "guard did not reject the harmful insertion"
assert res[True][1] == 0, "with the guard the incumbent must finish on time"
assert res[False][0] == 2 and res[False][1] != 0, "without the guard the incumbent should miss its deadline"
print("guard unit test passed")

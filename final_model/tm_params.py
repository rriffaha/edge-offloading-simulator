"""tm_params.py - parameters of the template (final-report) simulator. Units: ms, work units (wu), kB.
Values follow Tables 'Initial Simulator Inputs' and 'Initial Network Profiles' of the project template, except the aging client
GPU rate: 0.342 is the speed ratio measured on our two laptops (GTX 1660 Ti relative to RTX 5070 Ti Laptop; see calibration_tool/).
The edge GPU rate, the good/moderate/poor network profiles and the workload sizes are assumed values."""
import math

FPS = 60
DELTA = 1000.0 / FPS          # frame interval = relative deadline D (ms)
D = DELTA
N0, N = 300, 3600             # warm-up / evaluated jobs
MED_Z, SIGMA_W = 8.0, 0.45    # baseline demand: median (wu), log std
SIGMA_F = 0.10                # GPU service log std
MED_X, MED_Y, SIGMA_D = 60.0, 30.0, 0.35   # input/output payload medians (kB), log std
F_L = {"current": 1.0, "aging": 0.342}     # local GPU rate (wu/ms); aging = measured Predator/Zephyrus ratio
F_E = 3.0                     # edge GPU rate (wu/ms)
K_L, K_E = 2, 4               # local waiting limit / edge reservation limit
M_MARGIN = 1.0                # rule margin (ms)
BETA, DELTA_CONF = 0.10, 0.10 # edge cost weight / confidence tail
DMAX, NMIN = 5, 50            # tree depth / min leaf
H_TRIALS = 256                # counterfactual replications
S_PER = 400                   # training states per scenario
TRAIN_SEEDS = range(1, 21)
VAL_SEEDS = range(21, 26)
EVAL_SEEDS = range(101, 111)
ALPHAS = {"light": 0.7, "normal": 1.0, "heavy": 1.4}
LAM_LOW, LAM_HIGH = 0.05, 0.25  # background arrival rate (jobs/ms)

# round-trip propagation R (ms), uplink Bu / downlink Bd (kB/ms), jitter sJ (ms), loss p (per attempt)
NETS = {
    "good":     dict(name="good",     R=2.0,  Bu=50.0, Bd=80.0, sJ=0.3, p=0.001),
    "moderate": dict(name="moderate", R=7.0,  Bu=20.0, Bd=40.0, sJ=1.0, p=0.01),
    "poor":     dict(name="poor",     R=18.0, Bu=5.0,  Bd=10.0, sJ=3.0, p=0.03),
}

T_T975_9DF = 2.2621571627409915   # two-sided 95% Student-t, 9 degrees of freedom

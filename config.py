"""Parameters of the numerical experiments (Section 5 of the paper). All other scripts read them from here.

The paper writes the interaction matrix of the target as (beta / 2) A. The code uses mu = beta / 2 everywhere
(function arguments, file names, keys of the result files):
    Section 5.1, Curie-Weiss model               beta = 0.6, 1, 2             mu = 0.3, 0.5, 1.0
    Section 5.2, two-dimensional Ising model     beta = 0.22, 0.44, 0.66      mu = 0.11, 0.22, 0.33
In Section 5.2 it also uses the side L of the lattice (m = L^2) and k (n = k^3, T = 3k, step size 1 / k).
One sweep of Glauber dynamics is m single-site updates.

Every run has its own seed, computed from SEED and its parameters. The stored results are reproduced exactly only
if the values in this file are left as they are.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.join(HERE, "targets")              # target files, written by targets.py
RDIR = os.path.join(HERE, "results")              # one JSON file per run, and the two merged files
LDIR = os.path.join(HERE, "logs")
PY = sys.executable                               # the interpreter that starts the worker scripts

SEED = 2026

EVAL = 100_000                                    # N_eval: samples of p_* on which the loss is evaluated

# ----------------------------------------------------------------- Section 5.1: one-step gradient descent (Figure 1)
MS = [50, 100, 200]                               # visible units m
MUS_ONESTEP = [0.3, 0.5, 1.0]                     # mu = beta / 2; critical at beta = 1
NS_HIDDEN = [400 * 2 ** j for j in range(6)]      # hidden units n = 400, 800, ..., 12800
TRIALS_ONESTEP = 20                               # independent runs for each (m, mu, n)
GLAUBER_SWEEPS_ONESTEP = 5                        # sweeps per chain for the samples of F_theta(0)
EVAL_SWEEPS_ONESTEP = 200                         # sweeps per chain for the evaluation samples of p_*
ONESTEP_BATCH = 16384                             # chains simulated together

# A run draws N_MAX[m] samples once and uses the first N of them for N = 400, 800, ..., N_MAX[m]. N_MAX enters the
# seed and the batching of the chains, so it must not be changed. Figure 1 shows NS_SHOWN for every m: the runs with
# m = 200 are continued to 204800 samples (worker_onestep_ext.py); the values of m = 50 at N = 409600 are not used.
N_MAX = {50: 409600, 100: 204800, 200: 102400}
NS_SHOWN = [400 * 2 ** j for j in range(10)]      # 400, 800, ..., 204800
N_SHOWN = NS_SHOWN[-1]


def n_samples(m):
    """The nested sample sizes 400, 800, ..., N_MAX[m]."""
    return [400 * 2 ** j for j in range(int(round(math.log2(N_MAX[m] / 400))) + 1)]


# ----------------------------------------------------------------- Section 5.2: coordinate natural gradient descent
MUS_CNGD = [0.11, 0.22, 0.33]                     # mu = beta / 2; critical at beta = 0.4407 on the infinite lattice
KS = [4, 6, 8, 10, 12]                            # n = k^3 = 64, 216, 512, 1000, 1728 hidden units per block
S_PARAM = 3                                       # s in T = s n^(1/3) = s k
TRIALS_CNGD = 5                                   # independent runs for each curve
L_FIG2 = 9                                        # Figure 2: the 9 x 9 lattice ...
NS_FIG2 = [1000, 2000, 4000]                      # ... with these numbers N of samples per step
LS_FIG3 = [7, 10, 12]                             # Figure 3: these lattices ...
N_FIG3 = 2000                                     # ... with this number of samples per step
SWEEPS_BURN = 80                                  # sweeps from uniformly random states at t = 0
SWEEPS_STEP = 20                                  # further sweeps of the same chains at every later step
MIN_CHAINS = 2000                                 # max(N, MIN_CHAINS) chains are run; the first N are the samples

# A diagnostic that the paper does not use: an estimate of KL(F_theta || p_*) by annealed importance sampling (AIS),
# see worker_cngd.py. It is kept because it shares the random stream of the runs that computed it.
AIS_CHAINS = 500                                  # chains per estimate
SWEEPS_ANCH = 100                                 # AIS steps (in sweeps) between p_* and F_theta, each direction
SWEEPS_UNIF = 200                                 # AIS steps (in sweeps) from the uniform distribution to F_theta
ESS_MIN = 100                                     # smallest effective sample size for which an estimate is trusted
POOL = 400_000                                    # exact samples of p_* from which the AIS starts are drawn
CORR_SAMPLES = 1_000_000                          # exact samples of p_* for the reference pair correlations


def kl_diagnostic(k, N):
    """Whether the stored run with n = k^3 and N samples computed the KL diagnostic (all but n = 1728 and N = 1000)."""
    return k <= 10 and N >= 2000


def cngd_target_path(L, mu):
    return os.path.join(TDIR, f"cngd_L{L}_mu{mu}.pt")


def onestep_target_path(m, mu):
    return os.path.join(TDIR, f"onestep_m{m}_mu{mu}.pt")

"""One run of Algorithm 1 (one-step gradient descent) for every sample size N of Figure 1.

  python worker_onestep.py m mu n trial out.json            (started by run_figure1.py)

The run draws W^(0) and N_max = config.N_MAX[m] samples of F_theta(0) (Glauber dynamics, 5 sweeps from uniformly
random states). For every N = 400, 800, ..., N_max it forms W^(1) = -gamma hat g_N from the FIRST N samples and
evaluates the loss, so the samples are nested. Step size: gamma = 1 / sqrt(2 lambda) with lambda = mu (m - 2) / m.

Output (JSON): parameters, seed, and results[str(N)] = {"Lc": the loss of the paper, "L": the uncentred error, which
the paper does not use}.
"""
import json
import math
import os
import sys
import time

import torch

torch.set_num_threads(1)                              # one core per run
import config as cf                                   # noqa: E402
import one_step as os1                                # noqa: E402
import fastkern as fk                                 # noqa: E402


def gradients_nested(sigma, W0, S, N_list, row_block=8192, col_chunk=1024):
    """{N: hat g_N} for every N in the increasing list N_list, each from the first N rows of sigma (the samples) and
    of S (S_k = log f(sigma_k) - log p~_*(sigma_k) up to a constant).

    One pass accumulates G = sum_k sigma_k (tanh(sigma_k^T W0) S_k)^T and H = sum_k sigma_k tanh(sigma_k^T W0)^T in
    double precision; at every N in N_list, hat g_N = (G - mean(S_1, ..., S_N) H) / N.
    """
    m, n = W0.shape
    G = torch.zeros(m, n, dtype=torch.float64)
    H = torch.zeros(m, n, dtype=torch.float64)
    cum = torch.cumsum(S.double(), 0)
    grads = {}
    r = 0
    for Nj in N_list:
        while r < Nj:
            r1 = min(r + row_block, Nj)
            sb, Sb = sigma[r:r1], S[r:r1]
            for c in range(0, n, col_chunk):
                th = torch.tanh(sb @ W0[:, c:c + col_chunk])
                G[:, c:c + col_chunk] += (sb.T @ (th * Sb[:, None])).double()
                H[:, c:c + col_chunk] += (sb.T @ th).double()
            r = r1
        Sbar = cum[Nj - 1] / Nj
        grads[Nj] = ((G - Sbar * H) / Nj).float()
    return grads


def losses(W1, eval_set, lp_eval, const, Z):
    """(L, Loss) of the RBM with weights W1, as one_step.losses; lp_eval = log p~_* on the samples eval_set."""
    e = fk.lc_full(eval_set, W1).double() - const - lp_eval
    L = ((e ** 2).sum() / Z).item()
    Lc = (e.var(unbiased=False) / lp_eval.var(unbiased=False)).item()
    return L, Lc


def main():
    m, mu, n, trial, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    d = torch.load(cf.onestep_target_path(m, mu))
    P_A = d["P_A"].float()
    eval_set = d["eval"].float()
    Z, const = d["Z"], d["const"]
    log_p_star = os1.make_log_p_star(P_A)
    lp_eval = log_p_star(eval_set).double()
    N_list = cf.n_samples(m)
    N_max = N_list[-1]
    seed = cf.SEED + 7919 * trial + 104729 * n + 1299709 * N_max + int(1000 * mu) + 15485863 * (m - 100)
    gamma = math.sqrt(m / (2 * mu * (m - 2)))
    print(f"m={m} mu={mu} n={n} trial={trial} seed={seed} N_max={N_max} gamma={gamma:.4f}", flush=True)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    # Algorithm 1, lines 1-3: the initial weights and the samples of F_theta(0)
    W0 = torch.randn(m, n) / math.sqrt(n)
    sigma = fk.glauber_dynamics_fast(W0, N_max, cf.GLAUBER_SWEEPS_ONESTEP * m, batch=cf.ONESTEP_BATCH)
    t1 = time.perf_counter()
    # line 4: the empirical gradient for every N (the shift m / 2 keeps S small and drops out of hat g_N)
    S = fk.lc_full(sigma, W0) - m / 2.0 - log_p_star(sigma)
    grads = gradients_nested(sigma, W0, S, N_list)
    t2 = time.perf_counter()
    results = {}
    for N in N_list:
        W1 = -gamma * grads[N]                        # line 5
        L, Lc = losses(W1, eval_set, lp_eval, const, Z)
        results[str(N)] = {"L": L, "Lc": Lc}
        print(f"N={N:7d}: L={L:10.4g}  Lc={Lc:10.4g}", flush=True)
    t3 = time.perf_counter()
    res = dict(m=m, mu=mu, n=n, trial=trial, seed=seed, N_list=N_list, results=results,
               time=dict(sample=t1 - t0, grad=t2 - t1, eval=t3 - t2, total=t3 - t0), torch=torch.__version__)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(out + ".tmp", out)
    print(f"DONE in {(t3 - t0) / 60:.1f} min (sample {t1 - t0:.0f} s, grad {t2 - t1:.0f} s, eval {t3 - t2:.0f} s)",
          flush=True)


if __name__ == "__main__":
    main()

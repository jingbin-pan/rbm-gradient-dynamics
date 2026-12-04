"""One run of Algorithm 2 (coordinate natural gradient descent) on the L x L torus, for Figures 2 and 3.

  python worker_cngd.py L mu k N trial out.json            (started by run_figure2.py and run_figure3.py)

m = L^2 visible units, n = k^3 hidden units per block, T = 3k blocks, step size 1 / k, N samples per step.

Samples of F_theta(t): max(N, 2000) chains of Glauber dynamics, 80 sweeps from uniformly random states at t = 0 and
20 further sweeps of the same chains at every later step. The first N chains are the samples of the algorithm.

Loss (key "Lc"): the empirical variance of log f_theta - log p~_* over the 1e5 exact samples of p_* in the target
file, divided by the exact Var(log p~_*).

Output (JSON): parameters, seed and "hist", one record per step t = 0, ..., T. The paper uses "Lc" and "pgd" (whether
the constraint was active, which never happened). The other fields:
    R, opnorm, pgd_iters, normW    the bound 2 B_t, ||unconstrained solution||_op, iterations, ||W W^T - T I||_op
    varF, meanY, meanY_se          variance and mean of Y = log f_theta - log p~_* over the chains
    abs_mag, mom                   magnetisation of the chains; error of the pair correlations of the samples
    KL_*, ess_*                    the KL diagnostic

KL diagnostic (not used in the paper): at t = 0, k/2, k, ..., 3k, an estimate of KL(F_theta || p_*) by annealed
importance sampling. It draws from the random stream of the run, so a stored run is reproduced exactly only with
the diagnostic on or off as it was (config.kl_diagnostic). CNGD_NO_AIS=1 in the environment switches it off; the
launch scripts set it where needed.

SMOKE=1 in the environment shortens all chains by a factor of 50, for a quick test:
  SMOKE=1 python worker_cngd.py 7 0.11 4 2000 0 /tmp/test.json            (about 20 seconds)
"""
import json
import math
import os
import sys
import time

import torch

torch.set_num_threads(1)                              # one core per run
import config as cf                                   # noqa: E402
import cngd_2d as c2                                  # noqa: E402
import fastkern as fk                                 # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
NO_AIS = os.environ.get("CNGD_NO_AIS") == "1"
SCALE = 50 if SMOKE else 1
AIS_CHAINS = 100 if SMOKE else cf.AIS_CHAINS


class Target:
    """The target as stored in the target file d (see targets.py).

    sample(B) returns B exact samples of p_* for the KL diagnostic, taken from the pool in the target file in a
    random order fixed by `seed` (a generator of its own, so the random stream of the run is not touched)."""

    def __init__(self, d, seed):
        self.L, self.m, self.mu = d["L"], d["m"], d["mu"]
        self.device = torch.device("cpu")
        self.P_A = d["P_A"].float()
        self.A = d["A"].float()
        self.logZ, self.var_logp, self.normA = d["logZ"], d["var_logp"], d["normA"]
        self._pool = d["pool"]
        g = torch.Generator().manual_seed(seed)
        self._idx = torch.randperm(self._pool.shape[0], generator=g)
        self._pos = 0

    def log_p_tilde(self, sigma):
        return (sigma * (sigma @ self.P_A)).sum(1)

    def sample(self, B):
        if self._pos + B > len(self._idx):
            self._pos = 0
        out = self._pool[self._idx[self._pos:self._pos + B]].float()
        self._pos += B
        return out


def bracket_ok(rec):
    """KL diagnostic: the estimates in the two directions are reliable if both effective sample sizes reach ESS_MIN
    and the estimates agree within 10% (within 0.1 if they are below 1)."""
    width = abs(rec["KL_p2f"] - rec["KL_f2p"])
    return min(rec["ess_p2f"], rec["ess_f2p"]) >= cf.ESS_MIN and width < 0.1 * max(1.0, abs(rec["KL_p2f"]))


def kl_value(rec):
    """KL diagnostic: the midpoint of the upper bound "KL_p2f" and the lower bound "KL_f2p" if they are reliable,
    otherwise the estimate from the uniform distribution. Only printed in the log."""
    if "KL_p2f" not in rec:
        return None
    if bracket_ok(rec) or "KL_unif" not in rec:
        return 0.5 * (rec["KL_p2f"] + rec["KL_f2p"])
    return rec["KL_unif"]


def run_one(tg, k, N, eval_set, corr_exact, seed, log=print):
    """Algorithm 2 with n = k^3, T = 3k, gamma = 1 / k and N samples per step, for the target tg.

    eval_set: the evaluation samples of p_*; corr_exact: the pair correlations of p_* (for the record "mom").
    Returns (hist, timing): the records of the steps t = 0, ..., T, and the seconds spent on each part."""
    m = tg.m
    n, T, gamma = k ** 3, cf.S_PARAM * k, 1.0 / k
    STEPS, BURN_IN = cf.SWEEPS_STEP * m // SCALE, cf.SWEEPS_BURN * m // SCALE
    AIS_ANCH, AIS_UNIF = cf.SWEEPS_ANCH * m // SCALE, cf.SWEEPS_UNIF * m // SCALE
    torch.manual_seed(seed)
    W = torch.randn(m, n * T) / math.sqrt(n)          # lines 1-2 of Algorithm 2: all T blocks, entries N(0, 1/n)
    chains_n = max(N, cf.MIN_CHAINS)
    kl_points = {round(j * k / 2) for j in range(2 * cf.S_PARAM + 1)}       # steps with the KL diagnostic
    unif_points = {0, k // 2}
    eye = torch.eye(m)
    iu = torch.triu_indices(m, m, 1)
    rho = corr_exact[iu[0], iu[1]]
    lp_eval = tg.log_p_tilde(eval_set).double()
    hist = []
    timing = {"sample": 0.0, "solve": 0.0, "ais": 0.0, "other": 0.0}
    chains = None
    t_run = time.perf_counter()
    for t in range(T + 1):
        # ---- line 4: samples of F_theta(t); new chains at t = 0, then the chains of the previous step continue
        t0 = time.perf_counter()
        if t == 0:
            chains = fk.glauber_dynamics_fast(W, chains_n, BURN_IN, batch=chains_n)
        else:
            chains = fk.glauber_F_fast(W, STEPS, chains)
        Yall = fk.lc_full(chains, W) - tg.log_p_tilde(chains)      # Y = log f_theta - log p~_* up to a constant
        tau, Y = chains[:N], Yall[:N]                              # the N samples of the algorithm
        t1 = time.perf_counter()
        timing["sample"] += t1 - t0
        # ---- what is recorded about theta^(t)
        Yd = Yall.double()
        rec = {"t": t,
               "varF": (Yd.var(unbiased=False) / tg.var_logp).item(),
               "meanY": Yd.mean().item(),
               "meanY_se": (Yd.var() / chains_n).sqrt().item(),
               "abs_mag": chains.mean(1).abs().mean().item()}
        e = fk.lc_full(eval_set, W).double() - lp_eval
        rec["Lc"] = (e.var(unbiased=False) / tg.var_logp).item()   # the loss of Section 5.2
        sm = c2.corr_matrix(tau)[iu[0], iu[1]].double()
        rec["mom"] = (((sm - rho) ** 2).sum() / (rho ** 2).sum()).item()
        t2 = time.perf_counter()
        timing["other"] += t2 - t1
        # ---- KL diagnostic (not used in the paper; it advances the random stream of the run)
        if t in kl_points and not NO_AIS:
            z, ess = fk.ais_path_fast(W, tg, "p2f", AIS_CHAINS, AIS_ANCH, start=tg.sample(AIS_CHAINS))
            rec["KL_p2f"], rec["ess_p2f"] = rec["meanY"] - z, ess
            z, ess = fk.ais_path_fast(W, tg, "f2p", AIS_CHAINS, AIS_ANCH, init=chains)
            rec["KL_f2p"], rec["ess_f2p"] = rec["meanY"] + z, ess
            if t in unif_points or not bracket_ok(rec):
                z, ess = fk.ais_unif_fast(W, AIS_CHAINS, AIS_UNIF)
                rec["KL_unif"], rec["ess_unif"] = rec["meanY"] - z + tg.logZ, ess
        t3 = time.perf_counter()
        timing["ais"] += t3 - t2
        # ---- lines 5-6: solve the least squares problem for block t + 1 and move that block
        if t < T:
            normW = torch.linalg.matrix_norm(W @ W.T - T * eye, ord=2).item()
            R = 2.0 * tg.normA + normW                             # 2 B_t
            Lam, used_pgd, opn, its = c2.natural_gradient_block(tau, W[:, t * n:(t + 1) * n], Y, R)
            W[:, t * n:(t + 1) * n] -= gamma * Lam
            rec.update(R=R, opnorm=opn, pgd=used_pgd, pgd_iters=its, normW=normW)
        timing["solve"] += time.perf_counter() - t3
        hist.append(rec)
        msg = f"t={t:3d}/{T}  Lc={rec['Lc']:.4g} varF={rec['varF']:.4g} |M|={rec['abs_mag']:.3f}"
        if "KL_p2f" in rec:
            msg += (f"  KL={kl_value(rec):.4g} [f2p {rec['KL_f2p']:.4g} .. p2f {rec['KL_p2f']:.4g}, "
                    f"ess {min(rec['ess_p2f'], rec['ess_f2p']):.0f}")
            if "KL_unif" in rec:
                msg += f"; unif {rec['KL_unif']:.4g} ess {rec['ess_unif']:.0f}"
            msg += "]"
        if "pgd" in rec and rec["pgd"]:
            msg += f"  PGD({rec['pgd_iters']} it)"
        log(msg + f"  elapsed {(time.perf_counter() - t_run) / 3600:.2f} h")
    return hist, timing


def main():
    L, mu, k, N, trial, out = (int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
                               int(sys.argv[5]), sys.argv[6])
    d = torch.load(cf.cngd_target_path(L, mu))
    seed = cf.SEED + 7919 * trial + 104729 * k + 1299709 * N + int(1000 * mu) + 1000003 * (L - 7)
    tg = Target(d, seed + 1)
    eval_set = d["eval"].float()
    print(f"L={L} m={L * L} mu={mu} k={k} (n={k ** 3}, T={cf.S_PARAM * k}) N={N} trial={trial} seed={seed}  "
          f"log Z_*={tg.logZ:.3f} Var(log p~_*)={tg.var_logp:.3f}"
          f"{'  SMOKE' if SMOKE else ''}{'  NO AIS' if NO_AIS else ''}", flush=True)
    t0 = time.perf_counter()
    hist, timing = run_one(tg, k, N, eval_set, d["corr"], seed, log=lambda s: print(s, flush=True))
    timing["total"] = time.perf_counter() - t0
    res = dict(L=L, m=L * L, mu=mu, k=k, N=N, trial=trial, seed=seed, hist=hist, time=timing,
               params=dict(STEPS=cf.SWEEPS_STEP * L * L // SCALE, BURN_IN=cf.SWEEPS_BURN * L * L // SCALE,
                           AIS_ANCH=cf.SWEEPS_ANCH * L * L // SCALE, AIS_UNIF=cf.SWEEPS_UNIF * L * L // SCALE,
                           AIS_CHAINS=AIS_CHAINS, MIN_CHAINS=cf.MIN_CHAINS, S_PARAM=cf.S_PARAM, smoke=SMOKE,
                           ais=not NO_AIS),
               torch=torch.__version__)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(out + ".tmp", out)
    kls = [kl_value(r) for r in hist if "KL_p2f" in r]
    head = f"KL {kls[0]:.4g} -> {kls[-1]:.4g}" if kls else f"no KL estimate  Lc_0={hist[0]['Lc']:.4g}"
    print(f"DONE  {head}  Lc_T={hist[-1]['Lc']:.3g}  "
          f"[{timing['sample']:.0f}+{timing['solve']:.0f}+{timing['ais']:.0f}+{timing['other']:.0f} s "
          f"= {timing['total'] / 3600:.2f} h]", flush=True)


if __name__ == "__main__":
    main()

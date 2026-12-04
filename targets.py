"""Precompute what all runs with the same target share. Run once before the launch scripts.

  python targets.py              build every target file that does not exist yet (8 threads)

targets/onestep_m{m}_mu{mu}.pt     Section 5.1, Curie-Weiss model with m spins:
    P_A                         interaction matrix with zero diagonal
    eval                        the 1e5 evaluation samples of p_* (Glauber dynamics, 200 sweeps per chain)
    lp_mean, lp_var, abs_mag    statistics of the evaluation samples
    Z, const                    constants of the uncentred error L (not used in the paper)

targets/cngd_L{L}_mu{mu}.pt        Section 5.2, Ising model on the L x L torus:
    A, P_A, normA               adjacency matrix, interaction matrix mu A and its operator norm
    K, logZ, var_logp,
    E_edges, sup_logp           exact constants of the target (see cngd_2d.Torus2D)
    eval, eval_absmag           the 1e5 evaluation samples (exact samples of p_*), their mean absolute magnetisation
    corr, pool                  for the KL diagnostic only: pair correlations of p_*, exact samples for its starts

Every file is generated from its own seed.
"""
import os
import time

import torch

import config as cf
import one_step as os1
import cngd_2d as c2


def cngd_target(L, mu, threads=8):
    """Build targets/cngd_L{L}_mu{mu}.pt unless it exists. Returns its path."""
    path = cf.cngd_target_path(L, mu)
    if os.path.exists(path):
        return path
    torch.set_num_threads(threads)
    torch.manual_seed(cf.SEED + int(1000 * mu) + 1000003 * (L - 7))
    t0 = time.perf_counter()
    tg = c2.Torus2D(L, mu, torch.device("cpu"))
    ev = tg.sample(cf.EVAL, batch=20_000)
    corr = c2.corr_matrix(tg.sample(cf.CORR_SAMPLES, batch=20_000)).double()
    pool = tg.sample(cf.POOL, batch=20_000)
    d = dict(L=L, m=L * L, mu=mu, K=tg.K, P_A=tg.P_A.clone(), A=tg.A.clone(), logZ=tg.logZ, var_logp=tg.var_logp,
             normA=tg.normA, E_edges=tg.E_edges, sup_logp=tg.sup_logp, eval=ev.to(torch.int8), corr=corr,
             pool=pool.to(torch.int8), eval_absmag=ev.mean(1).abs().mean().item(),
             seconds=time.perf_counter() - t0)
    torch.save(d, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"cngd L={L:2d} mu={mu}: K/K_c={tg.K / c2.K_C:.3f} |P(A)|={tg.normA:.3f} log Z_*={tg.logZ:.3f} "
          f"Var(log p~_*)={tg.var_logp:.3f} E|M|/m={d['eval_absmag']:.3f}  ({d['seconds']:.0f} s)", flush=True)
    return path


def onestep_target(m, mu, threads=8):
    """Build targets/onestep_m{m}_mu{mu}.pt unless it exists. Returns its path."""
    path = cf.onestep_target_path(m, mu)
    if os.path.exists(path):
        return path
    torch.set_num_threads(threads)
    torch.manual_seed(cf.SEED + int(1000 * mu) + 15485863 * (m - 100))
    t0 = time.perf_counter()
    P_A, log_p_star, ev, Z, const = os1.curie_weiss_target(m, mu, torch.device("cpu"), n_eval=cf.EVAL,
                                                           eval_steps=cf.EVAL_SWEEPS_ONESTEP * m)
    lp = log_p_star(ev).double()
    d = dict(m=m, mu=mu, P_A=P_A.clone(), eval=ev.to(torch.int8), Z=Z, const=const, lp_mean=lp.mean().item(),
             lp_var=lp.var(unbiased=False).item(), abs_mag=ev.mean(1).abs().mean().item(),
             seconds=time.perf_counter() - t0)
    torch.save(d, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"onestep m={m:3d} mu={mu}: E[log p~*]={d['lp_mean']:.3f} Var={d['lp_var']:.3f} E|M|={d['abs_mag']:.3f} "
          f"Z={Z:.4g} const={const:.4f}  ({d['seconds']:.0f} s)", flush=True)
    return path


if __name__ == "__main__":
    os.makedirs(cf.TDIR, exist_ok=True)
    for m in cf.MS:
        for mu in cf.MUS_ONESTEP:
            onestep_target(m, mu)
    for L in sorted({cf.L_FIG2, *cf.LS_FIG3}):
        for mu in cf.MUS_CNGD:
            cngd_target(L, mu)
    print("ALL TARGETS READY", flush=True)

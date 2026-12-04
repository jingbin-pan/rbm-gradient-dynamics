"""Continue a finished run of worker_onestep.py to a larger sample size (used for m = 200: N = 102400 to 204800).

  python worker_onestep_ext.py m mu n trial N_new out.json            (started by run_figure1.py)

A finished run stores its loss values but not its samples, so it is generated again from its seed: the same W^(0)
and the same first N_old samples, followed by N_new - N_old further chains from the continued random stream.

As a check, the losses at the old sample sizes are computed again; they have to be identical to the stored ones.
The output has the format of worker_onestep.py, plus the outcome of this check under the key "check" (merge.py
refuses a continuation whose check failed).
"""
import json
import math
import os
import sys
import time

import torch

torch.set_num_threads(1)
import config as cf                                   # noqa: E402
import one_step as os1                                # noqa: E402
import fastkern as fk                                 # noqa: E402
import worker_onestep as wo                           # noqa: E402


def sample(W0, N, steps, batch, done, total, t0):
    """The N chains that fk.glauber_dynamics_fast(W0, N, steps, batch) draws, with a progress line per batch."""
    parts = []
    for start in range(0, N, batch):
        B = min(batch, N - start)
        parts.append(fk.glauber_dynamics_fast(W0, B, steps, batch=batch))
        print(f"sampled {done + start + B} of {total} chains  elapsed {time.perf_counter() - t0:.0f} s", flush=True)
    return torch.cat(parts, 0)


def main():
    m, mu, n, trial, N_new, out = (int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
                                   int(sys.argv[5]), sys.argv[6])
    name = f"onestep_m{m}_mu{mu}_n{n}_t{trial}"
    with open(os.path.join(cf.RDIR, "onestep", name + ".json")) as f:
        old = json.load(f)
    N_old = old["N_list"][-1]
    doublings = int(round(math.log2(N_new / N_old)))
    assert doublings >= 1 and N_old * 2 ** doublings == N_new, (N_old, N_new)
    N_list = old["N_list"] + [N_old * 2 ** j for j in range(1, doublings + 1)]
    seed = cf.SEED + 7919 * trial + 104729 * n + 1299709 * N_old + int(1000 * mu) + 15485863 * (m - 100)
    assert seed == old["seed"], (seed, old["seed"])
    d = torch.load(cf.onestep_target_path(m, mu))
    P_A = d["P_A"].float()
    eval_set = d["eval"].float()
    Z, const = d["Z"], d["const"]
    log_p_star = os1.make_log_p_star(P_A)
    lp_eval = log_p_star(eval_set).double()
    gamma = math.sqrt(m / (2 * mu * (m - 2)))
    print(f"m={m} mu={mu} n={n} trial={trial} seed={seed} N_old={N_old} N_new={N_new} gamma={gamma:.4f}", flush=True)
    steps = cf.GLAUBER_SWEEPS_ONESTEP * m
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    W0 = torch.randn(m, n) / math.sqrt(n)
    sig_a = sample(W0, N_old, steps, cf.ONESTEP_BATCH, 0, N_new, t0)                  # the samples of the original run
    t1 = time.perf_counter()
    S_a = fk.lc_full(sig_a, W0) - m / 2.0 - log_p_star(sig_a)                           # as in worker_onestep.py
    t2 = time.perf_counter()
    sig_b = sample(W0, N_new - N_old, steps, cf.ONESTEP_BATCH, N_old, N_new, t0)      # further chains, same stream
    t3 = time.perf_counter()
    S_b = fk.lc_full(sig_b, W0) - m / 2.0 - log_p_star(sig_b)
    sigma, S = torch.cat([sig_a, sig_b], 0), torch.cat([S_a, S_b], 0)
    del sig_a, sig_b
    grads = wo.gradients_nested(sigma, W0, S, N_list)
    t4 = time.perf_counter()
    results, worst, identical = {}, 0.0, True
    for N in N_list:
        L, Lc = wo.losses(-gamma * grads[N], eval_set, lp_eval, const, Z)
        results[str(N)] = {"L": L, "Lc": Lc}
        note = "new"
        if N <= N_old:                                # compare with the value stored by the original run
            o = old["results"][str(N)]
            rel = max(abs(L - o["L"]) / abs(o["L"]), abs(Lc - o["Lc"]) / abs(o["Lc"]))
            worst = max(worst, rel)
            same = L == o["L"] and Lc == o["Lc"]
            identical = identical and same
            note = "identical to the stored value" if same else f"STORED VALUE NOT REPRODUCED (rel. diff. {rel:.2e})"
        print(f"N={N:7d}: L={L:10.4g}  Lc={Lc:10.4g}  {note}", flush=True)
    t5 = time.perf_counter()
    res = dict(m=m, mu=mu, n=n, trial=trial, seed=seed, N_list=N_list, results=results,
               time=dict(sample=(t1 - t0) + (t3 - t2), grad=(t2 - t1) + (t4 - t3), eval=t5 - t4, total=t5 - t0,
                         sample_old=t1 - t0, sample_new=t3 - t2),
               torch=torch.__version__, extended_from=N_old,
               check=dict(identical=identical, max_rel_diff=worst, old_total_seconds=old["time"]["total"]))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(out + ".tmp", out)
    print(f"CHECK old values {'identical' if identical else 'NOT REPRODUCED'} (largest rel. diff. {worst:.2e})",
          flush=True)
    print(f"DONE in {(t5 - t0) / 60:.1f} min (sample {(t1 - t0) + (t3 - t2):.0f} s, grad {(t2 - t1) + (t4 - t3):.0f} s, "
          f"eval {t5 - t4:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

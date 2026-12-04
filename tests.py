"""Checks of the code.

  python tests.py            (one to two minutes on two threads)

Every check prints a line that ends with OK or FAILED; the script ends with ALL CHECKS PASSED or with an error status.

  1  fastkern.lc_full and lc_flipped against the plain formulas of one_step.py
  2  the nested gradients of worker_onestep.py against one_step.compute_kl_gradient_w on the first N samples
  3  worker_onestep.losses against one_step.losses
  4  both Glauber samplers of F_theta against the exact distribution, for an RBM with 9 visible units
  5  the fast Glauber sampler against the plain one, for an RBM of the size used in the experiments
  6  annealed importance sampling (plain and fast) against exact normalising constants, for 9 visible units
  7  cngd_2d.natural_gradient_block against the minimum-norm least squares solution, and its projected refinement
  8  cngd_2d.Torus2D (transfer matrix) against the enumeration of all states of the 3 x 3 lattice

The chains of the fast and the plain samplers are not identical (see fastkern.py), so checks 4 to 6 compare averages
over many chains, within the statistical error.
"""
import math
import sys
import time

import torch

import one_step as os1
import cngd_2d as c2
import fastkern as fk
import worker_onestep as wo

torch.set_num_threads(2)                              # after the imports: worker_onestep sets one thread
CPU = torch.device("cpu")
FAILED = []


def check(number, text, ok):
    print(f"[{number}] {text}  {'OK' if ok else 'FAILED'}", flush=True)
    if not ok:
        FAILED.append(number)


def random_spins(rows, m):
    return torch.randint(0, 2, (rows, m)).float() * 2 - 1


torch.manual_seed(0)

# ---- 1. lc: the fast evaluation against the plain one
m, k = 49, 6
n, T = k ** 3, 3 * k
W = torch.randn(m, n * T) / math.sqrt(n)
st = random_spins(3000, m)
plain = os1.log_f_centered(st, W, 2048)
rel = ((plain - fk.lc_full(st, W)).abs().max() / plain.abs().mean()).item()
check(1, f"lc_full against log_f_centered: largest difference {rel:.1e} of the typical value", rel < 1e-5)
rows, i = torch.arange(3000), torch.randint(0, m, (3000,))
s = st[rows, i]
plain = torch.zeros(3000)
for c in range(0, n * T, 512):                        # the formula of one_step.glauber_dynamics for a flipped spin
    Wc = W[:, c:c + 512]
    plain += os1.logcosh(st @ Wc - (2 * s).unsqueeze(1) * Wc[i]).sum(1)
rel = ((plain - fk.lc_flipped(st, rows, i, s, W)).abs().max() / plain.abs().mean()).item()
check(1, f"lc_flipped against the plain formula: largest difference {rel:.1e} of the typical value", rel < 1e-5)

# ---- 2. the gradients for nested sample sizes against the plain gradient on each prefix of the samples
m, n = 100, 800
P_A = 0.5 * torch.ones(m, m) / m
P_A.fill_diagonal_(0)
log_p_star = os1.make_log_p_star(P_A)
W0 = torch.randn(m, n) / math.sqrt(n)
sigma = random_spins(6400, m)
S = fk.lc_full(sigma, W0) - m / 2.0 - log_p_star(sigma)
grads = wo.gradients_nested(sigma, W0, S, [400, 800, 1600, 3200, 6400], row_block=1000, col_chunk=256)
worst = 0.0
for N, g in grads.items():
    ref = os1.compute_kl_gradient_w(W0, log_p_star, sigma[:N])
    worst = max(worst, ((g - ref).norm() / ref.norm()).item())
check(2, f"nested gradients against compute_kl_gradient_w: largest relative difference {worst:.1e}", worst < 1e-4)

# ---- 3. the loss with the fast lc against the plain one
ev = random_spins(20000, m)
lp = log_p_star(ev).double()
Z = (lp ** 2).sum().item()
const = 0.5 * (m - 1) / (m - 2)
W1 = -1.0 * grads[6400]
a = os1.losses(W1, log_p_star, ev, const, Z)
b = wo.losses(W1, ev, lp, const, Z)
check(3, f"losses: plain (L = {a[0]:.6g}, Loss = {a[1]:.6g}), fast (L = {b[0]:.6g}, Loss = {b[1]:.6g})",
      abs(a[0] - b[0]) / a[0] < 1e-5 and abs(a[1] - b[1]) / a[1] < 1e-5)

# ---- 4. both Glauber samplers against the exact distribution F_theta for 9 visible and 12 hidden units
m, n, chains_n = 9, 12, 20000
W = torch.randn(m, n) / math.sqrt(n)
states = c2.all_states(m, CPU)                        # all 512 configurations
lc = os1.log_f_centered(states, W).double()
p = torch.softmax(lc, 0)                              # F_theta
iu = torch.triu_indices(m, m, 1)
pairs = (states[:, iu[0]] * states[:, iu[1]]).double()         # sigma_i sigma_j for the 36 pairs i < j
feats = torch.cat([pairs, lc[:, None]], 1)            # statistics: the pair correlations and lc
exact = p @ feats
se = ((p @ feats ** 2 - exact ** 2) / chains_n).sqrt()         # standard error of an average over independent chains
for name, sampler in (("plain", os1.glauber_dynamics), ("fast", fk.glauber_dynamics_fast)):
    x = sampler(W, chains_n, 50 * m)                  # 50 sweeps from uniformly random states
    f = torch.cat([(x[:, iu[0]] * x[:, iu[1]]).double(), os1.log_f_centered(x, W).double()[:, None]], 1)
    z = ((f.mean(0) - exact) / se).abs().max().item()
    check(4, f"{name} sampler against exact F_theta (36 pair correlations and the mean of lc): "
             f"largest deviation {z:.1f} standard errors", z < 5)

# ---- 5. fast against plain sampler for m = 49, k = 4 (n = 64, T = 12): statistics of the chains after 3000 updates
tg = c2.Torus2D(7, 0.22, CPU)
W = torch.randn(49, 64 * 12) / math.sqrt(64)
init = random_spins(4000, 49)
t0 = time.perf_counter()
s_plain = c2.glauber_F(W, 3000, init)
t1 = time.perf_counter()
s_fast = fk.glauber_F_fast(W, 3000, init)
t2 = time.perf_counter()
stats = []
for x in (s_plain, s_fast):
    Y = (os1.log_f_centered(x, W, 2048) - tg.log_p_tilde(x)).double()
    M = x.mean(1).abs().double()
    stats.append((Y.mean().item(), (Y.std() / math.sqrt(len(Y))).item(),              # mean and standard error of Y
                  M.mean().item(), (M.std() / math.sqrt(len(M))).item()))             # ... and of |magnetisation|
zY = abs(stats[0][0] - stats[1][0]) / math.hypot(stats[0][1], stats[1][1])
zM = abs(stats[0][2] - stats[1][2]) / math.hypot(stats[0][3], stats[1][3])
check(5, f"mean of Y = lc - log p~_*: plain {stats[0][0]:.3f} +- {stats[0][1]:.3f}, fast {stats[1][0]:.3f} "
         f"+- {stats[1][1]:.3f}; mean |magnetisation|: plain {stats[0][2]:.4f}, fast {stats[1][2]:.4f} "
         f"+- {stats[1][3]:.4f}", zY < 4 and zM < 4)
print(f"    milliseconds per update of 4000 chains: plain {1e3 * (t1 - t0) / 3000:.1f}, fast {1e3 * (t2 - t1) / 3000:.1f}")

# ---- 6. annealed importance sampling against exact values on the 3 x 3 lattice (9 visible, 12 hidden units)
tg = c2.Torus2D(3, 0.22, CPU)
W = torch.randn(9, 12) / math.sqrt(12)
lc = os1.log_f_centered(states, W).double()
log_Z_theta = torch.logsumexp(lc, 0).item()           # log sum_sigma exp(lc(sigma))
log_ratio = log_Z_theta - tg.logZ                     # log of (sum exp(lc)) / Z_*
from_F = states[torch.multinomial(torch.softmax(lc, 0), 2000, replacement=True)]       # exact samples of F_theta
for name, unif, path in (("plain", c2.ais_unif, c2.ais_path), ("fast", fk.ais_unif_fast, fk.ais_path_fast)):
    u, _ = unif(W, 2000, 2000)
    p2f, _ = path(W, tg, "p2f", 2000, 2000)
    f2p, _ = path(W, tg, "f2p", 2000, 2000, init=from_F)
    err = max(abs(u - log_Z_theta), abs(p2f - log_ratio), abs(f2p + log_ratio))
    check(6, f"{name} annealed importance sampling: from uniform {u:.3f} (exact {log_Z_theta:.3f}), "
             f"p_* to F {p2f:.3f}, F to p_* {f2p:.3f} (exact +-{log_ratio:.3f})", err < 0.05)

# ---- 7. the block solve against the minimum-norm least squares solution, in double precision
for N in (40, 20):                                    # more and fewer samples than the 30 entries of Lambda
    m, n = 6, 5
    tau = random_spins(N, m).double()
    Wb = torch.randn(m, n, dtype=torch.float64) / math.sqrt(n)
    Y = torch.randn(N, dtype=torch.float64)
    Lam, used_pgd, opn, _ = c2.natural_gradient_block(tau, Wb, Y, R=1e9)
    H = torch.tanh(tau @ Wb)
    D = (tau[:, :, None] * H[:, None, :]).reshape(N, m * n)            # row k: D_k = tau_k h_k^T, flattened
    Dc, Yc = D - D.mean(0), Y - Y.mean()
    direct = (torch.linalg.pinv(Dc) @ Yc).reshape(m, n)
    rel = ((Lam - direct).norm() / direct.norm()).item()
    check(7, f"N = {N}: kernel form against pinv: relative difference {rel:.1e}", rel < 1e-6 and not used_pgd)

    def objective(x):
        return ((Dc @ x.reshape(-1) - Yc) ** 2).sum().item()

    R = 0.5 * opn                                     # a bound that the unconstrained solution violates
    Lam_R, used_pgd, _, iters = c2.natural_gradient_block(tau, Wb, Y, R=R)
    U, Sv, Vh = torch.linalg.svd(Lam, full_matrices=False)
    projected = U @ (torch.clamp(Sv, max=R)[:, None] * Vh)             # where the refinement starts
    norm_R = torch.linalg.matrix_norm(Lam_R, ord=2).item()
    check(7, f"N = {N}: with the bound R = {R:.3f}: ||Lambda||_op = {norm_R:.3f} after {iters} iterations; "
             f"objective {objective(Lam):.4f} (no bound) <= {objective(Lam_R):.4f} (refined) "
             f"<= {objective(projected):.4f} (projected)",
          used_pgd and norm_R <= R * (1 + 1e-9)
          and objective(Lam) <= objective(Lam_R) <= objective(projected) + 1e-12)

# ---- 8. the transfer matrix against the enumeration of the 512 states of the 3 x 3 lattice
st64 = states.double()
lp = tg.mu * (st64 * (st64 @ tg.A.double())).sum(1)   # log p~_* = sigma^T (mu A) sigma, in double precision
logZ = torch.logsumexp(lp, 0).item()
p = (lp - logZ).exp()                                 # p_*
mean_lp = (p * lp).sum().item()
var_lp = (p * (lp - mean_lp) ** 2).sum().item()
# log Z_* is exact up to rounding; the variance and the mean come from finite differences of log Z_* (step 1e-3)
check(8, f"log Z_*: {tg.logZ:.10f} (enumeration {logZ:.10f});  Var(log p~_*): {tg.var_logp:.6f} ({var_lp:.6f});  "
         f"mean of the sum over edges: {tg.E_edges:.5f} ({mean_lp / tg.K:.5f})",
      abs(tg.logZ - logZ) < 1e-9 and abs(tg.var_logp / var_lp - 1) < 1e-5
      and abs(tg.E_edges / (mean_lp / tg.K) - 1) < 1e-5)
x = tg.sample(1_000_000)
index = ((x > 0).long() * 2 ** torch.arange(9)).sum(1)                 # position of each sample in `states`
counts = torch.bincount(index, minlength=512).double()
expected = len(x) * p
chi2 = ((counts - expected) ** 2 / expected).sum().item()              # about 511 +- 32 if the samples follow p_*
check(8, f"1e6 exact samples against p_*: chi-square statistic {chi2:.0f} (expected 511 +- 32)", chi2 < 511 + 5 * 32)

if FAILED:
    sys.exit(f"FAILED CHECKS: {sorted(set(FAILED))}")
print("ALL CHECKS PASSED")

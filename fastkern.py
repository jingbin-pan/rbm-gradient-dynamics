"""Fast CPU versions of the samplers in one_step.py and cngd_2d.py. All runs of the paper use these.

They make the same updates and use the random stream in the same way as the plain versions. Only the evaluation of
lc = sum_j log cosh(sigma^T w_j) differs: the configurations with one spin flipped are formed explicitly and
multiplied into W; log cosh(x) = |x| + log(1 + exp(-2|x|)) - log 2 is computed in place; and the work is cut into
blocks that fit into the cache of one CPU core.

The values of lc therefore agree with the plain versions only up to rounding, and a chain can take a different path
from some update on. tests.py compares the values of lc and the statistics of the chains.
"""
import math

import torch

LN2 = math.log(2.0)
ROW_BLOCK = 2048            # rows per block
CHUNK_FLOATS = 100_000      # floats per temporary (rows of a block x columns of a chunk); 1e5 floats = 400 KB


def _logcosh_sum_inplace(x):
    """sum_j log cosh(x_kj) for every row k of x. Overwrites x."""
    x.abs_()
    t = torch.mul(x, -2.0)
    t.exp_().log1p_()                                               # log(1 + exp(-2|x|))
    x.add_(t)
    return x.sum(1) - x.shape[1] * LN2


def lc_full(state, W, chunk_floats=CHUNK_FLOATS, row_block=ROW_BLOCK):
    """lc = sum_j log cosh(sigma^T w_j) for every row sigma of state (as one_step.log_f_centered)."""
    B = state.shape[0]
    n = W.shape[1]
    out = torch.empty(B, dtype=state.dtype, device=state.device)
    for r0 in range(0, B, row_block):
        s = state[r0:r0 + row_block]
        rb = s.shape[0]
        chunk = max(16, min(n, chunk_floats // rb))
        acc = torch.zeros(rb, dtype=state.dtype, device=state.device)
        for c in range(0, n, chunk):
            acc += _logcosh_sum_inplace(s @ W[:, c:c + chunk])
        out[r0:r0 + rb] = acc
    return out


def lc_flipped(state, rows, i, s, W, chunk_floats=CHUNK_FLOATS):
    """lc after flipping, in row b of state, the coordinate i[b] (current value s[b]); rows = arange(len(state))."""
    sf = state.clone()
    sf[rows, i] = -s
    return lc_full(sf, W, chunk_floats)


# ----------------------------------------------------------------------------- Glauber dynamics of F_theta
def glauber_F_fast(W, num_steps, init, chunk_floats=CHUNK_FLOATS):
    """Single-site Glauber dynamics of F_theta continued from the states `init` for num_steps updates per chain
    (fast version of cngd_2d.glauber_F). Returns the new states."""
    m_, n = W.shape
    dtype = W.dtype
    state = init.clone()
    B = state.shape[0]
    rows = torch.arange(B, device=W.device)
    lc = lc_full(state, W, chunk_floats)
    for _ in range(num_steps):
        i = torch.randint(0, m_, (B,), device=W.device)             # the site updated in each chain
        s = state[rows, i]
        lc_flip = lc_flipped(state, rows, i, s, W, chunk_floats)
        delta = s * (lc - lc_flip)                                  # log f(sigma_i = +1) - log f(sigma_i = -1)
        # sigma_i = +1 with probability f(+1) / (f(+1) + f(-1)) = sigmoid(delta)
        new_s = torch.where(torch.rand(B, device=W.device) < torch.sigmoid(delta), 1.0, -1.0).to(dtype)
        lc = torch.where(new_s != s, lc_flip, lc)
        state[rows, i] = new_s
    return state


def glauber_dynamics_fast(W, N, num_steps, batch=16384, chunk_floats=CHUNK_FLOATS):
    """N chains of Glauber dynamics of F_theta from uniformly random states, num_steps updates each, `batch` chains
    at a time (fast version of one_step.glauber_dynamics). Returns the N final states."""
    m_, n = W.shape
    dtype = W.dtype
    out = []
    for start in range(0, N, batch):
        B = min(batch, N - start)
        state = torch.randint(0, 2, (B, m_), device=W.device, dtype=dtype) * 2 - 1
        out.append(glauber_F_fast(W, num_steps, state, chunk_floats))
    return torch.cat(out, 0)


# ----------------------------------------------------------------------------- annealed importance sampling
# Used only for the KL diagnostic of worker_cngd.py, which the paper does not report (see cngd_2d.py).
def ais_unif_fast(W, n_chains, n_beta, chunk_floats=CHUNK_FLOATS):
    """Fast version of cngd_2d.ais_unif: from the uniform distribution to F_theta.
    Returns (estimate of log sum_sigma exp(lc(sigma)), effective sample size)."""
    m_, nT = W.shape
    dtype = W.dtype
    B = n_chains
    state = torch.randint(0, 2, (B, m_), device=W.device, dtype=dtype) * 2 - 1
    rows = torch.arange(B, device=W.device)
    lc = lc_full(state, W, chunk_floats)
    logw = torch.zeros(B, device=W.device, dtype=torch.float64)
    dbeta = 1.0 / n_beta
    for k in range(1, n_beta + 1):
        logw += dbeta * lc.double()                                 # weight of the step to beta
        beta = k * dbeta
        i = torch.randint(0, m_, (B,), device=W.device)             # one Glauber update of exp(beta lc)
        s = state[rows, i]
        lc_flip = lc_flipped(state, rows, i, s, W, chunk_floats)
        delta = beta * s * (lc - lc_flip)
        new_s = torch.where(torch.rand(B, device=W.device) < torch.sigmoid(delta), 1.0, -1.0).to(dtype)
        lc = torch.where(new_s != s, lc_flip, lc)
        state[rows, i] = new_s
    lse = torch.logsumexp(logw, 0)
    logZ = m_ * math.log(2.0) + lse.item() - math.log(B)            # the uniform start has normalising constant 2^m
    ess = math.exp(2 * lse.item() - torch.logsumexp(2 * logw, 0).item())
    return logZ, ess


def ais_path_fast(W, tg, direction, n_chains, n_beta, init=None, start=None, chunk_floats=CHUNK_FLOATS):
    """Fast version of cngd_2d.ais_path: between p_* and F_theta, direction "p2f" or "f2p". For "p2f", `start` can
    supply the exact samples of p_* from which the chains start (otherwise tg.sample draws them).
    Returns (estimate of the log ratio of the normalising constants, effective sample size)."""
    m_, n = W.shape
    dtype = W.dtype
    B = n_chains
    if direction == "p2f":
        state = (start[:B].clone() if start is not None else tg.sample(B))
    else:
        state = init[:B].clone()
    P_A = tg.P_A
    rows = torch.arange(B, device=W.device)
    lc = lc_full(state, W, chunk_floats)
    h = state @ P_A                                                 # local fields of p~_*
    lp = (state * h).sum(1)                                         # log p~_*(state)
    logw = torch.zeros(B, device=W.device, dtype=torch.float64)
    sign = 1.0 if direction == "p2f" else -1.0
    beta = 0.0 if direction == "p2f" else 1.0
    d = 1.0 / n_beta
    for _ in range(n_beta):
        logw += sign * d * (lc - lp).double()                       # weight of the step from beta to beta + sign d
        beta += sign * d
        i = torch.randint(0, m_, (B,), device=W.device)             # one Glauber update of p_beta
        s = state[rows, i]
        lc_flip = lc_flipped(state, rows, i, s, W, chunk_floats)
        hi = h[rows, i]
        delta = (1.0 - beta) * 4.0 * hi + beta * s * (lc - lc_flip)     # log p_beta(sigma_i = +1) - log p_beta(sigma_i = -1)
        new_s = torch.where(torch.rand(B, device=W.device) < torch.sigmoid(delta), 1.0, -1.0).to(dtype)
        flipped = new_s != s
        lc = torch.where(flipped, lc_flip, lc)
        lp = lp + torch.where(flipped, -4.0 * s * hi, torch.zeros_like(lp))
        h += (new_s - s).unsqueeze(1) * P_A[i]
        state[rows, i] = new_s
    lse = torch.logsumexp(logw, 0)
    est = lse.item() - math.log(B)
    ess = math.exp(2 * lse.item() - torch.logsumexp(2 * logw, 0).item())
    return est, ess

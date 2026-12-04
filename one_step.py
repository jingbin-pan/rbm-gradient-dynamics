"""Model functions for the one-step gradient descent experiment (Algorithm 1, Section 5.1 of the paper).

The RBM has m visible units, n hidden units, an m x n weight matrix W and zero biases. Its unnormalised density is
f_theta(sigma) = prod_j 2 cosh(sigma^T w_j), with w_j the columns of W, and F_theta = f_theta / Z_theta. The target
is p_* proportional to p~_*(sigma) = exp(sigma^T P(A) sigma), where P(A) is the interaction matrix with zero diagonal.

Conventions of all scripts
  * A batch of configurations is a float tensor of shape (number of configurations, m) with entries -1 and 1.
  * `lc` is log f_theta(sigma) - n log 2 = sum_j log cosh(sigma^T w_j). The constant cancels in everything that is
    computed, and leaving it out keeps the numbers small in single precision.

These are the plain implementations. The runs take the target from here; for the sampler, the gradient and the loss
they use the faster versions in fastkern.py and worker_onestep.py, which tests.py checks against this file.
"""
import math

import torch

DTYPE = torch.float32
LN2 = math.log(2.0)


# ----------------------------------------------------------------------------- the RBM
def logcosh(x):
    """log cosh(x) elementwise, without overflow for large |x|."""
    return torch.logaddexp(x, -x) - LN2


def log_f_centered(sigma, W, chunk_cols=None):
    """lc = sum_j log cosh(sigma^T w_j) for every row of sigma, in column chunks of chunk_cols if given."""
    n = W.shape[1]
    if chunk_cols is None or n <= chunk_cols:
        return logcosh(sigma @ W).sum(dim=1)
    out = torch.zeros(sigma.shape[0], device=sigma.device, dtype=sigma.dtype)
    for j in range(0, n, chunk_cols):
        out += logcosh(sigma @ W[:, j:j + chunk_cols]).sum(dim=1)
    return out


def glauber_dynamics(W, N, num_steps, batch=16384, chunk_floats=int(1.5e6)):
    """N approximate samples of F_theta: N chains of single-site Glauber dynamics from uniformly random states,
    num_steps updates each, simulated `batch` chains at a time. An update picks a site i at random and sets
    sigma_i = +1 with probability f(sigma_i = +1) / (f(sigma_i = +1) + f(sigma_i = -1))."""
    m_, n = W.shape
    device, dtype = W.device, W.dtype
    out = []
    for start in range(0, N, batch):
        B = min(batch, N - start)
        chunk = max(32, min(n, chunk_floats // B))
        state = torch.randint(0, 2, (B, m_), device=device, dtype=dtype) * 2 - 1
        rows = torch.arange(B, device=device)
        lc = torch.zeros(B, device=device, dtype=dtype)
        for c in range(0, n, chunk):
            lc += logcosh(state @ W[:, c:c + chunk]).sum(1)
        for _ in range(num_steps):
            i = torch.randint(0, m_, (B,), device=device)
            s = state[rows, i]                                   # current value of coordinate i
            two_s = (2 * s).unsqueeze(1)
            lc_flip = torch.zeros(B, device=device, dtype=dtype)
            for c in range(0, n, chunk):
                Wc = W[:, c:c + chunk]
                x_flip = state @ Wc - two_s * Wc[i]              # sigma W after flipping sigma_i
                lc_flip += logcosh(x_flip).sum(1)
            delta = s * (lc - lc_flip)                           # log f(sigma_i = +1) - log f(sigma_i = -1)
            new_s = torch.where(torch.rand(B, device=device) < torch.sigmoid(delta), 1.0, -1.0).to(dtype)
            lc = torch.where(new_s != s, lc_flip, lc)
            state[rows, i] = new_s
        out.append(state)
    return torch.cat(out, 0)


# ----------------------------------------------------------------------------- Algorithm 1
def compute_kl_gradient_w(W, log_p_star, sigma, chunk_cols=1024):
    """The empirical gradient of Algorithm 1 (line 4) from the samples sigma (N x m) of F_theta:

        hat g_N = (1/N) sum_k grad_W log f(sigma_k) (S_k - mean(S)),      S_k = log f(sigma_k) - log p~_*(sigma_k),

    with grad_W log f(sigma) = sigma tanh(sigma^T W). S is computed up to a constant, which the centring removes."""
    m_, n = W.shape
    N = sigma.shape[0]
    S = log_f_centered(sigma, W, chunk_cols) - m_ / 2.0 - log_p_star(sigma)
    S = S - S.mean()
    grad = torch.empty_like(W)
    for j in range(0, n, chunk_cols):
        x = sigma @ W[:, j:j + chunk_cols]
        grad[:, j:j + chunk_cols] = sigma.T @ (torch.tanh(x) * S.unsqueeze(1)) / N
    return grad


def losses(W1, log_p_star, eval_samples, const, Z, chunk_cols=2048, batch=50000):
    """(L, Loss) of the RBM with weights W1 on the samples tau_k = eval_samples of p_*.

        Loss = Var_k(log f(tau_k) - log p~_*(tau_k)) / Var_k(log p~_*(tau_k))      the loss of Section 5.1
        L    = (1/Z) sum_k |lc(tau_k) - const - log p~_*(tau_k)|^2                 without centring; not used in the paper
    """
    errs = []
    for start in range(0, eval_samples.shape[0], batch):
        s = eval_samples[start:start + batch]
        errs.append((log_f_centered(s, W1, chunk_cols) - const - log_p_star(s)).double())
    e = torch.cat(errs)
    L = ((e ** 2).sum() / Z).item()
    lp = log_p_star(eval_samples).double()
    Lc = (e.var(unbiased=False) / lp.var(unbiased=False)).item()
    return L, Lc


# ----------------------------------------------------------------------------- the target
def make_log_p_star(P_A):
    """The function sigma -> log p~_*(sigma) = sigma^T P(A) sigma (one value per row of sigma)."""
    return lambda s: torch.sum(s * (s @ P_A), dim=1)


def glauber_ising(P_A, N, num_steps, batch=int(1e5)):
    """N approximate samples of p_* proportional to exp(sigma^T P_A sigma): N chains of single-site Glauber dynamics
    from uniformly random states, num_steps updates each. P_A is symmetric with zero diagonal."""
    m_ = P_A.shape[0]
    device, dtype = P_A.device, P_A.dtype
    out = []
    for start in range(0, N, batch):
        B = min(batch, N - start)
        state = torch.randint(0, 2, (B, m_), device=device, dtype=dtype) * 2 - 1
        h = state @ P_A                                          # local fields (B, m)
        rows = torch.arange(B, device=device)
        for _ in range(num_steps):
            i = torch.randint(0, m_, (B,), device=device)
            s = state[rows, i]
            hi = h[rows, i]
            # sigma^T P_A sigma = 2 sigma_i h_i + const  =>  log p(+1) - log p(-1) = 4 h_i
            new_s = torch.where(torch.rand(B, device=device) < torch.sigmoid(4 * hi), 1.0, -1.0).to(dtype)
            h += ((new_s - s).unsqueeze(1)) * P_A[i]
            state[rows, i] = new_s
        out.append(state)
    return torch.cat(out, 0)


def curie_weiss_target(m, mu, device, n_eval, eval_steps):
    """The target of Section 5.1: interaction matrix mu (1/m) 1 1^T (Curie-Weiss model, beta = 2 mu).

    Returns (P_A, log_p_star, eval_samples, Z, const): the matrix with zero diagonal, the function log p~_*, n_eval
    samples of p_* (Glauber dynamics, eval_steps updates each), and the two constants of the uncentred error L."""
    A = mu * torch.ones(m, m, device=device, dtype=DTYPE) / m
    P_A = A.clone()
    P_A.fill_diagonal_(0)
    log_p_star = make_log_p_star(P_A)
    eval_samples = glauber_ising(P_A, n_eval, eval_steps)
    Z = (log_p_star(eval_samples).double() ** 2).sum().item()
    const = mu * (m - 1) / (m - 2)
    return P_A, log_p_star, eval_samples, Z, const

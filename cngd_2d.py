"""Model functions for the coordinate natural gradient descent experiment (Algorithm 2, Section 5.2 of the paper).

Target: A is the adjacency matrix of the L x L square lattice with periodic boundary conditions (a torus) and
P(A) = mu A, so that log p~_*(sigma) = 2 mu sum_{edges} sigma_i sigma_j. This is the two-dimensional Ising model
with coupling K = 2 mu (the inverse temperature beta of the paper), critical on the infinite lattice at
K_c = log(1 + sqrt 2) / 2.

Torus2D gives log Z_*, Var(log p~_*) and exact samples of p_* by the transfer matrix. natural_gradient_block solves
the least squares problem of Algorithm 2 (line 5). The plain samplers at the end have faster versions in
fastkern.py, which the runs use. See one_step.py for the conventions.
"""
import math

import torch

import one_step as os1

DTYPE = torch.float32
K_C = 0.5 * math.log(1.0 + math.sqrt(2.0))               # critical coupling of the infinite lattice (beta_c = 0.4407)


# ----------------------------------------------------------------------------- the target
def all_states(m, device):
    """All 2^m configurations of m spins as the rows of a (2^m, m) tensor with entries -1 and 1."""
    idx = torch.arange(2 ** m, device=device)
    bits = (idx[:, None] >> torch.arange(m, device=device)[None, :]) & 1
    return bits.float() * 2 - 1


def torus_adjacency(L_, device):
    """Adjacency matrix of the L x L torus; site (i, j) has index i L + j."""
    m = L_ * L_
    A = torch.zeros(m, m, device=device, dtype=DTYPE)
    for i in range(L_):
        for j in range(L_):
            s = i * L_ + j
            for di, dj in ((0, 1), (1, 0)):
                t = ((i + di) % L_) * L_ + (j + dj) % L_
                A[s, t] = 1.0
                A[t, s] = 1.0
    return A


class Torus2D:
    """The Ising model p_* proportional to exp(sigma^T P(A) sigma) on the L x L torus, P(A) = mu A.

    Transfer matrix. A configuration is a sequence of L rows r_0, ..., r_{L-1}, each one of the 2^L row states. With
    T(r, r') = exp(K e_row(r) + K e_int(r, r')), where e_row sums sigma_i sigma_j over the bonds inside a row and
    e_int over the bonds between two adjacent rows, p~_* = prod_j T(r_j, r_{j+1}) (indices modulo L). Hence
    Z_* = tr(T^L), and the rows are sampled one after the other:

        P(r_0) = (T^L)(r_0, r_0) / tr(T^L),      P(r_j | r_{j-1}, r_0) proportional to T(r_{j-1}, r_j) (T^(L-j))(r_j, r_0).

    Attributes: P_A; normA = ||P(A)||_op; logZ = log Z_*; var_logp = Var(log p~_*) = K^2 (d/dK)^2 log Z_*, by a
    central second difference; E_edges, the mean of the sum over the edges; sup_logp, the maximum of |log p~_*|.
    """

    def __init__(self, L_, mu, device):
        self.L, self.m, self.mu, self.device = L_, L_ * L_, mu, device
        self.A = torus_adjacency(L_, device)
        self.P_A = mu * self.A                                   # zero diagonal
        self.normA = torch.linalg.matrix_norm(self.P_A, ord=2).item()
        self.K = 2.0 * mu
        self.S = all_states(L_, device).double()                 # 2^L row states
        self.e_row = (self.S * self.S.roll(-1, dims=1)).sum(1)   # periodic bonds inside a row
        self.e_int = self.S @ self.S.T                           # bonds between adjacent rows
        self._build(self.K)
        self.logZ = self.logZ_of(self.K)
        h = 1e-3
        lp, lm = self.logZ_of(self.K + h), self.logZ_of(self.K - h)
        self.E_edges = (lp - lm) / (2 * h)                       # E[sum_edges sigma sigma]
        self.var_logp = self.K ** 2 * (lp - 2 * self.logZ + lm) / h ** 2   # Var(log p~_*)
        self.sup_logp = self.K * 2 * self.m                      # ||log p~_*||_inf

    def _build(self, K):
        """T (divided by its largest entry exp(c)), its powers T^0, ..., T^L and the distribution of the first row."""
        logT = K * (self.e_row[:, None] + self.e_int)            # T(r, r') = exp(K e_row(r) + K e_int(r, r'))
        self.c = logT.max().item()
        self.T = (logT - self.c).exp()
        self.pows = [torch.eye(2 ** self.L, device=self.device, dtype=torch.float64)]
        for _ in range(self.L):
            self.pows.append(self.pows[-1] @ self.T)
        self.p_first = torch.diagonal(self.pows[self.L]) / torch.trace(self.pows[self.L])

    def logZ_of(self, K):
        """log Z_* at coupling K."""
        logT = K * (self.e_row[:, None] + self.e_int)
        c = logT.max().item()
        P = torch.linalg.matrix_power((logT - c).exp(), self.L)
        return math.log(torch.trace(P).item()) + c * self.L

    def log_p_tilde(self, sigma):
        """log p~_*(sigma) = sigma^T P(A) sigma for every row of sigma."""
        return (sigma * (sigma @ self.P_A)).sum(1)

    def sample(self, N, batch=200_000):
        """N exact independent samples of p_*, as an (N, m) tensor."""
        return torch.cat([self._sample(min(batch, N - s)) for s in range(0, N, batch)])

    def _sample(self, N):
        L_ = self.L
        rows = torch.empty(N, L_, dtype=torch.long, device=self.device)
        rows[:, 0] = torch.multinomial(self.p_first, N, replacement=True)
        r0 = rows[:, 0]
        for j in range(1, L_):
            w = self.T[rows[:, j - 1]] * self.pows[L_ - j][:, r0].T   # P(r_j | r_{j-1}, r_0)
            rows[:, j] = torch.multinomial(w / w.sum(1, keepdim=True), 1).squeeze(1)
        return self.S[rows].reshape(N, L_ * L_).to(DTYPE)


def corr_matrix(X):
    """Empirical pair correlations (1/N) sum_k x_k x_k^T of the rows of X."""
    return X.T @ X / X.shape[0]


# ----------------------------------------------------------------------------- the natural gradient step
def natural_gradient_block(tau, W_block, Y, R, rtol=None, max_pgd=1000, tol=1e-5):
    """The update direction of one block: the least squares problem in line 5 of Algorithm 2.

    tau: N x m samples of F_theta. W_block: the m x n block. Y_k = log f_theta(tau_k) - log p~_*(tau_k), up to a
    constant. R: the bound on the operator norm (2 B_t in the paper). With D_k = tau_k h_k^T, h_k = tanh(W_block^T tau_k),
    the gradient of log f_theta(tau_k) with respect to the block, the problem is

        minimise (1/N) sum_k | <Lambda, D_k - mean(D)> - (Y_k - mean(Y)) |^2      subject to ||Lambda||_op <= R.

    Without the constraint, the minimiser of smallest norm is Lambda = sum_k alpha_k (D_k - mean(D)), where alpha
    solves the N x N system with the centred Gram matrix of <D_k, D_l> = (tau_k^T tau_l)(h_k^T h_l); eigenvalues below
    rtol times the largest are treated as zero. If this Lambda violates the constraint, it is projected onto it
    (singular values clipped at R) and refined by projected gradient descent (at most max_pgd iterations, until a
    step is shorter than tol).

    Returns (Lambda, whether projected gradient descent was used, ||unconstrained solution||_op, iterations).
    """
    N, m = tau.shape
    H = torch.tanh(tau @ W_block)                                   # N x n
    K = (tau @ tau.T) * (H @ H.T) / N                               # Gram matrix of D_k = tau_k h_k^T
    Kc = K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()   # centred features
    Yc = Y - Y.mean()
    evals, evecs = torch.linalg.eigh(Kc)
    if rtol is None:
        rtol = N * torch.finfo(Kc.dtype).eps                       # torch.linalg.pinv default
    keep = evals > rtol * evals[-1]
    alpha = evecs[:, keep] @ ((evecs[:, keep].T @ Yc) / evals[keep]) / N
    mu_D = tau.T @ H / N                                            # empirical mean of D
    Lam = tau.T @ (alpha[:, None] * H) - alpha.sum() * mu_D         # D_c^T alpha
    opn = torch.linalg.matrix_norm(Lam, ord=2).item()
    if opn <= R:
        return Lam, False, opn, 0
    eta = 1.0 / (2.0 * N * evals[-1].item())                        # 1 / (Lipschitz constant of the gradient)

    def proj(Lm):
        U, Sv, Vh = torch.linalg.svd(Lm, full_matrices=False)
        return U @ (torch.clamp(Sv, max=R)[:, None] * Vh)

    x = proj(Lam)
    it = 0
    for it in range(1, max_pgd + 1):
        r = ((tau @ x) * H).sum(1) - (mu_D * x).sum() - Yc          # D_c x - Y_c
        grad = 2.0 * (tau.T @ (r[:, None] * H) - r.sum() * mu_D)    # 2 D_c^T r
        x_new = proj(x - eta * grad)
        if torch.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new
    return x, True, opn, it


# ----------------------------------------------------------------------------- plain samplers (see fastkern.py)
def glauber_F(W, num_steps, init, chunk_floats=int(1.5e6)):
    """Single-site Glauber dynamics of F_theta continued from the states `init` for num_steps updates per chain."""
    m_, n = W.shape
    device, dtype = W.device, W.dtype
    state = init.clone()
    B = state.shape[0]
    chunk = max(32, min(n, chunk_floats // B))
    rows = torch.arange(B, device=device)
    lc = torch.zeros(B, device=device, dtype=dtype)
    for c in range(0, n, chunk):
        lc += os1.logcosh(state @ W[:, c:c + chunk]).sum(1)
    for _ in range(num_steps):
        i = torch.randint(0, m_, (B,), device=device)
        s = state[rows, i]
        two_s = (2 * s).unsqueeze(1)
        lc_flip = torch.zeros(B, device=device, dtype=dtype)
        for c in range(0, n, chunk):
            Wc = W[:, c:c + chunk]
            lc_flip += os1.logcosh(state @ Wc - two_s * Wc[i]).sum(1)
        delta = s * (lc - lc_flip)
        new_s = torch.where(torch.rand(B, device=device) < torch.sigmoid(delta), 1.0, -1.0).to(dtype)
        lc = torch.where(new_s != s, lc_flip, lc)
        state[rows, i] = new_s
    return state


# ----------------------------------------------------------------------------- annealed importance sampling
# Used only for the KL diagnostic of worker_cngd.py, which the paper does not report. A chain moves from a start
# distribution to a target distribution through intermediate ones p_beta (one Glauber update per step) and collects
# an importance weight; the mean weight estimates the ratio of the two normalising constants.
def ais_unif(W, n_chains, n_beta, chunk_floats=int(1.5e6)):
    """Annealed importance sampling from the uniform distribution to F_theta along exp(beta lc), beta from 0 to 1 in
    n_beta steps. Returns (estimate of log sum_sigma exp(lc(sigma)), effective sample size of the weights)."""
    m_, nT = W.shape
    device, dtype = W.device, W.dtype
    B = n_chains
    chunk = max(32, min(nT, chunk_floats // B))
    state = torch.randint(0, 2, (B, m_), device=device, dtype=dtype) * 2 - 1
    rows = torch.arange(B, device=device)
    lc = torch.zeros(B, device=device, dtype=dtype)
    for c in range(0, nT, chunk):
        lc += os1.logcosh(state @ W[:, c:c + chunk]).sum(1)
    logw = torch.zeros(B, device=device, dtype=torch.float64)
    dbeta = 1.0 / n_beta
    for k in range(1, n_beta + 1):
        logw += dbeta * lc.double()
        beta = k * dbeta
        i = torch.randint(0, m_, (B,), device=device)
        s = state[rows, i]
        two_s = (2 * s).unsqueeze(1)
        lc_flip = torch.zeros(B, device=device, dtype=dtype)
        for c in range(0, nT, chunk):
            Wc = W[:, c:c + chunk]
            lc_flip += os1.logcosh(state @ Wc - two_s * Wc[i]).sum(1)
        delta = beta * s * (lc - lc_flip)
        new_s = torch.where(torch.rand(B, device=device) < torch.sigmoid(delta), 1.0, -1.0).to(dtype)
        lc = torch.where(new_s != s, lc_flip, lc)
        state[rows, i] = new_s
    lse = torch.logsumexp(logw, 0)
    logZ = m_ * math.log(2.0) + lse.item() - math.log(B)
    ess = math.exp(2 * lse.item() - torch.logsumexp(2 * logw, 0).item())
    return logZ, ess


def ais_path(W, tg, direction, n_chains, n_beta, init=None, chunk_floats=int(1.5e6)):
    """Annealed importance sampling between p_* (beta = 0) and F_theta (beta = 1) along
    exp((1 - beta) log p~_* + beta lc), in n_beta steps. Direction "p2f": from exact samples of p_* to F_theta;
    "f2p": from the samples `init` of F_theta to p_*.

    Returns (estimate of log(Z_end / Z_start), where F_theta counts with Z = sum_sigma exp(lc(sigma)); effective
    sample size of the weights). The expectation of the estimate is a lower bound."""
    m_, n = W.shape
    device, dtype = W.device, W.dtype
    B = n_chains
    state = tg.sample(B) if direction == "p2f" else init[:B].clone()
    P_A = tg.P_A
    chunk = max(32, min(n, chunk_floats // B))
    rows = torch.arange(B, device=device)
    lc = torch.zeros(B, device=device, dtype=dtype)
    for c in range(0, n, chunk):
        lc += os1.logcosh(state @ W[:, c:c + chunk]).sum(1)
    h = state @ P_A                                   # local fields of p~_*
    lp = (state * h).sum(1)                           # log p~_*(state)
    logw = torch.zeros(B, device=device, dtype=torch.float64)
    sign = 1.0 if direction == "p2f" else -1.0
    beta = 0.0 if direction == "p2f" else 1.0
    d = 1.0 / n_beta
    for _ in range(n_beta):
        logw += sign * d * (lc - lp).double()         # (beta_k - beta_{k-1}) * Y(sigma_{k-1})
        beta += sign * d
        i = torch.randint(0, m_, (B,), device=device)
        s = state[rows, i]
        two_s = (2 * s).unsqueeze(1)
        lc_flip = torch.zeros(B, device=device, dtype=dtype)
        for c in range(0, n, chunk):
            Wc = W[:, c:c + chunk]
            lc_flip += os1.logcosh(state @ Wc - two_s * Wc[i]).sum(1)
        hi = h[rows, i]
        delta = (1.0 - beta) * 4.0 * hi + beta * s * (lc - lc_flip)   # log p_beta(sigma_i = +1) - log p_beta(sigma_i = -1)
        new_s = torch.where(torch.rand(B, device=device) < torch.sigmoid(delta), 1.0, -1.0).to(dtype)
        flipped = new_s != s
        lc = torch.where(flipped, lc_flip, lc)
        lp = lp + torch.where(flipped, -4.0 * s * hi, torch.zeros_like(lp))
        h += (new_s - s).unsqueeze(1) * P_A[i]
        state[rows, i] = new_s
    lse = torch.logsumexp(logw, 0)
    est = lse.item() - math.log(B)
    ess = math.exp(2 * lse.item() - torch.logsumexp(2 * logw, 0).item())
    return est, ess

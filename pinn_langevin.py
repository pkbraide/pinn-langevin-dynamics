"""
pinn_langevin.py
================

Physics-Informed Neural Estimation of Langevin (Fokker-Planck) Dynamics
from Scalar Time-Series Data.

Given a scalar time series x_0, x_1, ..., x_N sampled at fixed spacing dt
(a stock index, a turbulent velocity signal, an EEG channel, ...), this
script learns two neural networks

    D1_theta(x)  ~  drift      (first Kramers-Moyal coefficient)
    D2_theta(x)  ~  diffusion  (second Kramers-Moyal coefficient, D2 > 0)

that define the effective stochastic differential equation (SDE)

    dX_t = D1(X_t) dt + sqrt(2 D2(X_t)) dW_t

The networks are trained with a composite loss:

    L = L_data (short-time transition-density negative log-likelihood)
      + lambda_pde * L_pde  (stationary Fokker-Planck PDE residual)
      + lambda_reg * L_reg  (Sobolev / H1 smoothness penalty)

L_pde is the "physics-informed" term: it is computed purely from the
network's own output and its derivatives via autograd (no closed-form
target), exactly as in Raissi, Perdikaris & Karniadakis (2019), but the
governing equation here is the (data-derived) Fokker-Planck equation
rather than a known PDE with fixed coefficients.

Optimization is two-staged and mathematically motivated:
  1) Adam (stochastic, robust, cheap curvature-free steps) to reach a
     good basin.
  2) L-BFGS (deterministic quasi-Newton, full-batch) to polish the
     solution to high precision, exploiting the smoothness of the loss
     landscape once close to the optimum.
lambda_pde is not fixed: it is re-balanced every few epochs using the
gradient-norm heuristic of Wang, Teng & Perdikaris (2021), which keeps
the data and physics terms contributing comparably-sized gradients to
theta throughout training.

See README.md for the full mathematical derivation.

Usage
-----
    python pinn_langevin.py --mode synthetic --potential double_well
    python pinn_langevin.py --mode csv --csv data/my_series.csv --column value
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------
# 1. Data: synthetic Langevin simulation or real CSV time series
# --------------------------------------------------------------------------

def true_drift_diffusion(potential: str):
    """Ground-truth D1, D2 for synthetic benchmarks (numpy, vectorized)."""
    if potential == "double_well":
        # V(x) = x^4 - 2x^2  =>  D1 = -V'(x) = -4x^3 + 4x
        def d1(x):
            return -4.0 * x ** 3 + 4.0 * x

        def d2(x):
            # state-dependent (multiplicative) noise, as in real financial /
            # turbulence data, where volatility depends on the state itself
            return 0.3 * (1.0 + 0.5 * x ** 2)

        return d1, d2

    if potential == "ornstein_uhlenbeck":
        def d1(x):
            return -0.8 * x

        def d2(x):
            return 0.25 * np.ones_like(x)

        return d1, d2

    raise ValueError(f"unknown potential '{potential}'")


def simulate_langevin(n_steps: int, dt: float, potential: str, seed: int) -> np.ndarray:
    """Euler-Maruyama simulation of dX_t = D1(X)dt + sqrt(2 D2(X)) dW_t."""
    rng = np.random.default_rng(seed)
    d1, d2 = true_drift_diffusion(potential)
    x = np.zeros(n_steps, dtype=np.float64)
    x[0] = 0.1
    dW = rng.normal(0.0, math.sqrt(dt), size=n_steps - 1)
    for t in range(n_steps - 1):
        xt = x[t]
        x[t + 1] = xt + d1(xt) * dt + math.sqrt(max(2.0 * d2(xt), 1e-12)) * dW[t]
    return x


def load_csv_series(csv_path: str, column: str) -> np.ndarray:
    import csv
    values = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            values.append(float(row[column]))
    return np.asarray(values, dtype=np.float64)


# --------------------------------------------------------------------------
# 2. Empirical Kramers-Moyal coefficients (finite-tau estimator, for
#    diagnostics / sanity-check plots against the learned networks)
# --------------------------------------------------------------------------

def empirical_kramers_moyal(x: np.ndarray, dt: float, n_bins: int = 40):
    """Standard binned estimator:
        D1_hat(x) ~ E[(x_{t+1}-x_t)   | x_t in bin] / dt
        D2_hat(x) ~ E[(x_{t+1}-x_t)^2 | x_t in bin] / (2 dt)
    """
    dx = x[1:] - x[:-1]
    x0 = x[:-1]
    edges = np.linspace(x0.min(), x0.max(), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    d1 = np.full(n_bins, np.nan)
    d2 = np.full(n_bins, np.nan)
    idx = np.digitize(x0, edges) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() < 5:
            continue
        d1[b] = dx[mask].mean() / dt
        d2[b] = (dx[mask] ** 2).mean() / (2.0 * dt)
    return centers, d1, d2


# --------------------------------------------------------------------------
# 3. Networks
# --------------------------------------------------------------------------

class SineLayer(nn.Module):
    """SIREN layer: y = sin(omega_0 * (Wx + b)) with the Sitzmann et al.
    (2020) initialization scheme.

    Tanh MLPs are biased toward low-frequency functions (spectral bias),
    which shows up here as under-fitting near the domain boundaries where
    data is sparse and the drift/diffusion curves are far from flat. Sine
    activations, combined with this init, preserve the input signal's
    frequency spectrum through depth and remove that bias.
    """

    def __init__(self, in_features: int, out_features: int, is_first: bool = False,
                 omega_0: float = 30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            fan_in = self.linear.in_features
            if self.is_first:
                # first layer sees raw (unit-scale) input, so use the wider
                # 1/fan_in bound from the SIREN paper
                bound = 1.0 / fan_in
            else:
                bound = math.sqrt(6.0 / fan_in) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class MLP(nn.Module):
    def __init__(self, hidden: int = 64, depth: int = 3,
                 first_omega_0: float = 30.0, hidden_omega_0: float = 30.0):
        super().__init__()
        layers: list[nn.Module] = [SineLayer(1, hidden, is_first=True, omega_0=first_omega_0)]
        for _ in range(depth - 1):
            layers.append(SineLayer(hidden, hidden, is_first=False, omega_0=hidden_omega_0))

        # final readout is a plain linear layer (no sine), initialized with
        # the same SIREN bound so its output scale matches the last hidden
        # layer's activations
        final_linear = nn.Linear(hidden, 1)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden) / hidden_omega_0
            final_linear.weight.uniform_(-bound, bound)
            final_linear.bias.zero_()
        layers.append(final_linear)

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DriftNet(MLP):
    """D1_theta(x): unconstrained (drift may have either sign)."""
    pass


class DiffusionNet(MLP):
    """D2_theta(x): softplus output enforces the physical constraint D2 > 0,
    which is required for the SDE / Fokker-Planck equation to be well posed.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = super().forward(x)
        return nn.functional.softplus(raw) + 1e-6


# --------------------------------------------------------------------------
# 4. Losses
# --------------------------------------------------------------------------

def nll_loss(d1_net, d2_net, x_t, x_tp1, dt):
    """Negative log-likelihood of the Euler-Maruyama (Gaussian) short-time
    propagator  p(x_{t+dt} | x_t) ~ N(x_t + D1(x_t) dt, 2 D2(x_t) dt).
    """
    D1 = d1_net(x_t)
    D2 = d2_net(x_t)
    mean = x_t + D1 * dt
    var = 2.0 * D2 * dt
    residual = x_tp1 - mean
    nll = 0.5 * torch.log(2 * math.pi * var) + 0.5 * (residual ** 2) / var
    return nll.mean()


def fokker_planck_residual(d1_net, d2_net, x_grid, log_p, dlog_p, d2log_p):
    """Stationary Fokker-Planck residual (unreduced, one value per point).

    Stationary FPE:  d/dx[D1 p] = d^2/dx^2[D2 p]

    We evaluate both sides analytically in terms of D1, D2, their x-derivatives
    (via autograd) and the empirical log-density p(x) (and its derivatives,
    estimated once via KDE and supplied as constants), so the residual is a
    differentiable function of theta = (params of D1_net, D2_net) only.

    Returns the raw (signed) residual per point -- callers either reduce it
    into a loss (fokker_planck_residual_loss) or use its magnitude to score
    points for residual-based adaptive refinement (rar_select_points).
    """
    x_grid = x_grid.clone().requires_grad_(True)
    D1 = d1_net(x_grid)
    D2 = d2_net(x_grid)

    dD1_dx = torch.autograd.grad(D1, x_grid, grad_outputs=torch.ones_like(D1),
                                  create_graph=True)[0]
    dD2_dx = torch.autograd.grad(D2, x_grid, grad_outputs=torch.ones_like(D2),
                                  create_graph=True)[0]
    d2D2_dx2 = torch.autograd.grad(dD2_dx, x_grid, grad_outputs=torch.ones_like(dD2_dx),
                                    create_graph=True)[0]

    # log_p/dlog_p/d2log_p come back as (N,) from the KDE while D1, D2 and
    # their derivatives are (N,1); reshape before combining so this is an
    # elementwise (N,1) computation, not an (N,1)*(N,) outer-product broadcast.
    log_p = log_p.view(-1, 1)
    dlog_p = dlog_p.view(-1, 1)
    d2log_p = d2log_p.view(-1, 1)
    p = torch.exp(log_p)

    # LHS = d/dx[D1 p] = D1' p + D1 p'   ,   p' = p * dlog_p
    lhs = dD1_dx * p + D1 * p * dlog_p

    # RHS = d^2/dx^2[D2 p]
    #     = D2'' p + 2 D2' p' + D2 p''
    #   with p'  = p * dlog_p
    #        p'' = p * (dlog_p^2 + d2log_p)
    p_prime = p * dlog_p
    p_double_prime = p * (dlog_p ** 2 + d2log_p)
    rhs = d2D2_dx2 * p + 2.0 * dD2_dx * p_prime + D2 * p_double_prime

    return lhs - rhs


def fokker_planck_residual_loss(d1_net, d2_net, x_grid, log_p, dlog_p, d2log_p):
    """Mean-squared Fokker-Planck residual over x_grid.

    weight by p(x) itself: an L2(p dx) norm, i.e. importance-sampled since
    x_grid is already drawn from p (the data), so a plain mean suffices.
    """
    residual = fokker_planck_residual(d1_net, d2_net, x_grid, log_p, dlog_p, d2log_p)
    return (residual ** 2).mean()


def sobolev_reg(d1_net, d2_net, x_grid):
    """H1 smoothness penalty: penalizes large derivatives of D1, D2, guarding
    against overfitting / non-physical high-frequency wiggles."""
    x_grid = x_grid.clone().requires_grad_(True)
    D1 = d1_net(x_grid)
    D2 = d2_net(x_grid)
    dD1 = torch.autograd.grad(D1, x_grid, grad_outputs=torch.ones_like(D1), create_graph=True)[0]
    dD2 = torch.autograd.grad(D2, x_grid, grad_outputs=torch.ones_like(D2), create_graph=True)[0]
    return (dD1 ** 2).mean() + (dD2 ** 2).mean()


# --------------------------------------------------------------------------
# 5. KDE utilities to turn data into log p(x), d/dx log p(x), d^2/dx^2 log p(x)
#    (needed only as fixed constants inside L_pde; not differentiated w.r.t.)
# --------------------------------------------------------------------------

@dataclass
class GaussianKDE:
    data: torch.Tensor
    bandwidth: float

    def log_prob_and_derivs(self, x: torch.Tensor):
        """Returns log p(x), d/dx log p(x), d^2/dx^2 log p(x) at points x,
        for a Gaussian-kernel density estimate built from self.data.
        Computed in closed form (no autograd needed / no graph through data).
        """
        h = self.bandwidth
        M = self.data.numel()
        data = self.data.view(1, -1)          # (1, M)
        xq = x.view(-1, 1)                    # (N, 1)
        diff = xq - data                      # (N, M)
        w = torch.exp(-0.5 * (diff / h) ** 2)  # unnormalized Gaussian kernels
        Z = w.sum(dim=1) + 1e-12                        # (N,)  = sum_i kernel(x, x_i)

        # d/dx w_i = -diff/h^2 * w_i  => d/dx Z = sum_i dw_i
        dZ = (-diff / h ** 2 * w).sum(dim=1)
        # d^2/dx^2 w_i = w_i * ((diff/h^2)^2 - 1/h^2)
        d2Z = (w * ((diff / h ** 2) ** 2 - 1.0 / h ** 2)).sum(dim=1)

        # normalizing constant so that p(x) = Z(x) / (M h sqrt(2pi)) integrates to 1;
        # it is an additive constant in log-space, so it leaves dlog_p, d2log_p
        # unchanged but is essential to get the correct *scale* of p(x) itself,
        # which enters L_pde multiplicatively (see fokker_planck_residual_loss).
        log_norm_const = math.log(M * h * math.sqrt(2.0 * math.pi))

        log_p = torch.log(Z) - log_norm_const
        dlog_p = dZ / Z
        d2log_p = d2Z / Z - (dZ / Z) ** 2
        return log_p, dlog_p, d2log_p


def silverman_bandwidth(x: np.ndarray) -> float:
    n = len(x)
    sigma = x.std()
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    A = min(sigma, iqr / 1.34) if iqr > 0 else sigma
    return 0.9 * A * n ** (-1.0 / 5.0)


# --------------------------------------------------------------------------
# 6. Adaptive loss weighting (gradient-norm balancing; Wang et al. 2021)
# --------------------------------------------------------------------------

def grad_norm(loss: torch.Tensor, params) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=True, create_graph=False,
                                 allow_unused=True)
    total = 0.0
    for g in grads:
        if g is not None:
            total += g.pow(2).sum().item()
    return math.sqrt(total + 1e-12)


# --------------------------------------------------------------------------
# 6b. Residual-Based Adaptive Refinement (RAR; Lu et al. 2021 "DeepXDE")
#
# The PDE residual is only ever evaluated at points drawn from the empirical
# data density, which is sparse near the domain edges -- exactly where the
# fit was under-powered. RAR periodically probes a wide candidate pool
# (padded beyond the observed data range so it actually reaches into the
# boundary region), scores every candidate by its current residual
# magnitude, and keeps the worst-offending points as extra collocation
# points for L_pde. This concentrates physics-loss gradient signal where
# the PDE is least satisfied instead of spending it uniformly over x.
# --------------------------------------------------------------------------

def rar_select_points(d1_net, d2_net, kde: "GaussianKDE", lo: float, hi: float,
                       pool_size: int, n_add: int, pad_frac: float) -> torch.Tensor:
    pad = pad_frac * (hi - lo)
    x_cand = (lo - pad) + (hi - lo + 2 * pad) * torch.rand(pool_size, 1)

    log_p, dlog_p, d2log_p = kde.log_prob_and_derivs(x_cand.view(-1))
    residual = fokker_planck_residual(d1_net, d2_net, x_cand,
                                       log_p.detach(), dlog_p.detach(), d2log_p.detach())
    scores = residual.detach().abs().view(-1)

    k = min(n_add, pool_size)
    top_idx = torch.topk(scores, k=k).indices
    return x_cand[top_idx].detach()


# --------------------------------------------------------------------------
# 7. Training
# --------------------------------------------------------------------------

@dataclass
class Config:
    mode: str = "synthetic"
    potential: str = "double_well"
    csv_path: str | None = None
    csv_column: str = "value"
    n_steps: int = 20000
    dt: float = 0.01
    seed: int = 0
    hidden: int = 64
    depth: int = 3
    adam_epochs: int = 2000
    lbfgs_steps: int = 200
    batch_size: int = 512
    # SIREN is far more step-size sensitive than the old Tanh MLP: at the
    # Tanh-tuned lr=2e-3, occasional large steps phase-lock sine neurons
    # into an input-insensitive state they don't recover from, and over a
    # long run the nets quietly collapse to a flat D1=0, D2=const solution
    # (confirmed by ablation -- good fit through epoch ~800, flat by 2000,
    # independent of RAR/clipping/lambda_pde floor). lr=5e-4 removed the
    # collapse entirely in testing.
    lr: float = 5e-4
    lambda_reg: float = 1e-4
    lambda_pde_cap: float = 0.05
    # Floor on lambda_pde: the gradient-norm heuristic only ever pulls
    # lambda_pde *down* toward whatever ratio keeps gradient magnitudes
    # balanced, with nothing stopping it decaying arbitrarily close to 0
    # over a long run. Once it gets small enough the physics term stops
    # meaningfully constraining the fit at all, and L_data + L_reg alone
    # have a degenerate flat D1=0, D2=const solution available to them --
    # confirmed by ablation: with lambda_pde decayed to ~0.006, plain Adam
    # (no RAR, no L-BFGS) collapses both nets to flat lines by epoch 2000.
    # The floor keeps a physics-consistency pressure present for the whole
    # run so that basin stays unreachable.
    lambda_pde_floor: float = 0.02
    rebalance_every: int = 50
    # Momentum for the gradient-norm balancing loop (Wang et al. 2021).
    # Applied both to the raw per-batch gradient-norm estimates (gd, gp) and
    # to the lambda_pde blend itself, so a single noisy minibatch can't yank
    # lambda_pde down the way the un-smoothed loop did (0.046 -> 0.030).
    pde_momentum: float = 0.95
    # SIREN frequency hyperparameters (Sitzmann et al. 2020).
    siren_first_omega0: float = 30.0
    siren_hidden_omega0: float = 30.0
    grad_clip_norm: float = 5.0
    # Residual-based adaptive refinement (RAR).
    rar_every: int = 200
    rar_pool_size: int = 2000
    rar_add_points: int = 100
    rar_pad_frac: float = 0.15
    outdir: str = "figures"


def train(cfg: Config):
    set_seed(cfg.seed)

    # ---- data -----------------------------------------------------------
    if cfg.mode == "synthetic":
        x_raw = simulate_langevin(cfg.n_steps, cfg.dt, cfg.potential, cfg.seed)
        d1_true, d2_true = true_drift_diffusion(cfg.potential)
    elif cfg.mode == "csv":
        assert cfg.csv_path is not None, "--csv is required in csv mode"
        x_raw = load_csv_series(cfg.csv_path, cfg.csv_column)
        d1_true = d2_true = None
    else:
        raise ValueError(cfg.mode)

    # normalize (zero mean, unit std) -- standard practice, keeps the
    # network inputs / SDE coefficients in a well-conditioned numeric range
    mu, sigma = x_raw.mean(), x_raw.std()
    x_norm = (x_raw - mu) / sigma
    # dt is invariant under this affine rescaling; D1, D2 are not (X = mu + sigma*Y
    # implies D1_Y(y) = D1_X(x)/sigma and D2_Y(y) = D2_X(x)/sigma^2). We train
    # entirely in Y-space and un-scale D1, D2 only for plotting.
    dt_eff = cfg.dt

    x_t = torch.tensor(x_norm[:-1], dtype=torch.float32).view(-1, 1)
    x_tp1 = torch.tensor(x_norm[1:], dtype=torch.float32).view(-1, 1)
    N = x_t.shape[0]

    # KDE landmarks: the Gaussian-kernel density estimate costs O(|query| x
    # |landmarks|). Using all N points as landmarks would be O(N^2) and is
    # unnecessary -- a bounded random subsample gives a statistically
    # equivalent density estimate at a fraction of the cost.
    n_landmarks = min(2000, N)
    landmark_idx = torch.randperm(N)[:n_landmarks]
    kde = GaussianKDE(data=x_t[landmark_idx].view(-1).clone(),
                      bandwidth=silverman_bandwidth(x_norm[:-1]))

    # Fixed collocation set for the PDE residual during the full-batch
    # L-BFGS stage (again bounded, for the same reason).
    n_colloc = min(2000, N)
    colloc_idx = torch.randperm(N)[:n_colloc]
    x_colloc = x_t[colloc_idx].detach()

    d1_net = DriftNet(cfg.hidden, cfg.depth,
                       first_omega_0=cfg.siren_first_omega0, hidden_omega_0=cfg.siren_hidden_omega0)
    d2_net = DiffusionNet(cfg.hidden, cfg.depth,
                           first_omega_0=cfg.siren_first_omega0, hidden_omega_0=cfg.siren_hidden_omega0)
    params = list(d1_net.parameters()) + list(d2_net.parameters())

    optimizer = torch.optim.Adam(params, lr=cfg.lr)

    # lambda_pde is re-balanced adaptively (Wang et al. 2021 gradient-norm
    # heuristic) but capped: with abundant data, the Fokker-Planck term is a
    # *soft consistency regularizer* on top of the maximum-likelihood fit,
    # not a competing objective that should be allowed to dominate it.
    lambda_pde = cfg.lambda_pde_cap
    gd_ema = gp_ema = 0.0  # momentum state for the raw gradient-norm estimates
    ema_initialized = False
    history = {"data": [], "pde": [], "reg": [], "lambda_pde": []}

    x_lo, x_hi = float(x_t.min()), float(x_t.max())
    x_rar = torch.empty(0, 1)  # RAR-selected boundary collocation points

    # ---------------- Stage 1: Adam -------------------------------------
    for epoch in range(cfg.adam_epochs):
        perm = torch.randperm(N)[: cfg.batch_size]
        xb_t, xb_tp1 = x_t[perm], x_tp1[perm]

        # Residual-based adaptive refinement: every rar_every epochs, probe a
        # wide pool of candidates (padded past the observed data range) with
        # the *current* networks and keep the highest-residual ones as extra
        # PDE collocation points, concentrating them near the boundaries
        # where data is sparse and the fit was weakest.
        if epoch > 0 and epoch % cfg.rar_every == 0:
            x_rar = rar_select_points(d1_net, d2_net, kde, x_lo, x_hi,
                                       cfg.rar_pool_size, cfg.rar_add_points,
                                       cfg.rar_pad_frac)

        optimizer.zero_grad()
        L_data = nll_loss(d1_net, d2_net, xb_t, xb_tp1, dt_eff)

        x_grid = xb_t.detach()
        if x_rar.numel() > 0:
            x_grid = torch.cat([x_grid, x_rar], dim=0)
        log_p, dlog_p, d2log_p = kde.log_prob_and_derivs(x_grid.view(-1))
        L_pde = fokker_planck_residual_loss(d1_net, d2_net, x_grid,
                                             log_p.detach(), dlog_p.detach(), d2log_p.detach())
        L_reg = sobolev_reg(d1_net, d2_net, x_grid)

        if epoch % cfg.rebalance_every == 0:
            gd_raw = grad_norm(L_data, params)
            gp_raw = grad_norm(L_pde, params)
            if not ema_initialized:
                gd_ema, gp_ema = gd_raw, gp_raw
                ema_initialized = True
            else:
                # momentum-smooth the *inputs* to the ratio first: a single
                # noisy minibatch's gradient norm was what caused lambda_pde
                # to plunge prematurely (0.046 -> 0.030) even through the
                # blend below, since that blend was chasing an already-noisy
                # target_ratio every step.
                gd_ema = cfg.pde_momentum * gd_ema + (1 - cfg.pde_momentum) * gd_raw
                gp_ema = cfg.pde_momentum * gp_ema + (1 - cfg.pde_momentum) * gp_raw
            target_ratio = min(gd_ema / (gp_ema + 1e-8), cfg.lambda_pde_cap)
            lambda_pde = cfg.pde_momentum * lambda_pde + (1 - cfg.pde_momentum) * target_ratio
            lambda_pde = max(lambda_pde, cfg.lambda_pde_floor)

        loss = L_data + lambda_pde * L_pde + cfg.lambda_reg * L_reg
        loss.backward()
        # SIREN's higher-order derivatives (needed for the second-derivative
        # D2''(x) term in L_pde) can occasionally spike in magnitude, e.g.
        # right after RAR adds fresh boundary points the nets haven't fit
        # yet. Clip so a single spike can't permanently derail the weights
        # into a degenerate flat solution. Clipped per-network (not on the
        # combined parameter vector): D1 enters the NLL mean scaled by dt,
        # so its gradient norm is naturally much smaller than D2's -- a
        # joint clip would rescale by D2's norm and crush D1's signal to
        # near-zero, which is exactly what caused the drift net to collapse
        # to a flat line during testing.
        torch.nn.utils.clip_grad_norm_(d1_net.parameters(), cfg.grad_clip_norm)
        torch.nn.utils.clip_grad_norm_(d2_net.parameters(), cfg.grad_clip_norm)
        optimizer.step()

        history["data"].append(L_data.item())
        history["pde"].append(L_pde.item())
        history["reg"].append(L_reg.item())
        history["lambda_pde"].append(lambda_pde)

        if epoch % 200 == 0 or epoch == cfg.adam_epochs - 1:
            print(f"[Adam {epoch:5d}] L_data={L_data.item():.4f}  "
                  f"L_pde={L_pde.item():.6f}  lambda_pde={lambda_pde:.3e}  "
                  f"L_reg={L_reg.item():.6f}  n_rar={x_rar.shape[0]}")

    # One final RAR round so the L-BFGS polish stage also gets boundary
    # coverage, with a larger point budget since it runs full-batch anyway.
    x_rar = rar_select_points(d1_net, d2_net, kde, x_lo, x_hi,
                               cfg.rar_pool_size, cfg.rar_add_points * 2, cfg.rar_pad_frac)

    # ---------------- Stage 2: L-BFGS (full batch, quasi-Newton polish) --
    x_grid_full = torch.cat([x_colloc, x_rar], dim=0) if x_rar.numel() > 0 else x_colloc
    log_p_full, dlog_p_full, d2log_p_full = kde.log_prob_and_derivs(x_grid_full.view(-1))
    log_p_full, dlog_p_full, d2log_p_full = (log_p_full.detach(), dlog_p_full.detach(),
                                              d2log_p_full.detach())

    lbfgs = torch.optim.LBFGS(params, lr=0.5, max_iter=cfg.lbfgs_steps,
                               history_size=20, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        L_data = nll_loss(d1_net, d2_net, x_t, x_tp1, dt_eff)
        L_pde = fokker_planck_residual_loss(d1_net, d2_net, x_grid_full,
                                             log_p_full, dlog_p_full, d2log_p_full)
        L_reg = sobolev_reg(d1_net, d2_net, x_grid_full)
        loss = L_data + lambda_pde * L_pde + cfg.lambda_reg * L_reg
        loss.backward()
        return loss

    final_loss = lbfgs.step(closure)
    print(f"[L-BFGS] final total loss = {final_loss.item():.6f}")

    return d1_net, d2_net, x_raw, mu, sigma, history, (d1_true, d2_true), kde, x_rar


# --------------------------------------------------------------------------
# 8. Plotting / evaluation
# --------------------------------------------------------------------------

def evaluate_and_plot(cfg: Config, d1_net, d2_net, x_raw, mu, sigma, history,
                       truth, kde, x_rar=None):
    d1_true, d2_true = truth
    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    x_grid_orig = np.linspace(np.percentile(x_raw, 1), np.percentile(x_raw, 99), 300)
    x_grid_norm = (x_grid_orig - mu) / sigma
    xq = torch.tensor(x_grid_norm, dtype=torch.float32).view(-1, 1)

    with torch.no_grad():
        D1_y = d1_net(xq).numpy().ravel()
        D2_y = d2_net(xq).numpy().ravel()

    # un-scale to original units: X = mu + sigma Y
    #   D1_X(x) = D1_Y(y) * sigma / dt-invariant... derived in comment above:
    #   D1_Y(y) = D1_X(x)/sigma  =>  D1_X(x) = D1_Y(y) * sigma
    #   D2_Y(y) = D2_X(x)/sigma^2 => D2_X(x) = D2_Y(y) * sigma^2
    D1_x = D1_y * sigma
    D2_x = D2_y * sigma ** 2

    centers, d1_emp, d2_emp = empirical_kramers_moyal(x_raw, cfg.dt)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ax.plot(x_grid_orig, D1_x, label="learned $D^{(1)}_\\theta(x)$", lw=2)
    ax.plot(centers, d1_emp, "o", ms=3, alpha=0.5, label="empirical Kramers-Moyal")
    if d1_true is not None:
        ax.plot(x_grid_orig, d1_true(x_grid_orig), "--", label="ground truth", color="k")
    if x_rar is not None and x_rar.numel() > 0:
        x_rar_orig = x_rar.detach().numpy().ravel() * sigma + mu
        ax.plot(x_rar_orig, np.full_like(x_rar_orig, ax.get_ylim()[0]), "|",
                color="tab:red", ms=8, alpha=0.6, label="RAR collocation pts")
    ax.set_xlabel("$x$"); ax.set_ylabel("$D^{(1)}(x)$ (drift)")
    ax.set_title("Learned drift"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(x_grid_orig, D2_x, label="learned $D^{(2)}_\\theta(x)$", lw=2, color="tab:orange")
    ax.plot(centers, d2_emp, "o", ms=3, alpha=0.5, label="empirical Kramers-Moyal")
    if d2_true is not None:
        ax.plot(x_grid_orig, d2_true(x_grid_orig), "--", label="ground truth", color="k")
    ax.set_xlabel("$x$"); ax.set_ylabel("$D^{(2)}(x)$ (diffusion)")
    ax.set_title("Learned diffusion"); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(history["data"], label="$L_{data}$")
    ax.plot(history["pde"], label="$L_{pde}$ (raw, unweighted)")
    ax.set_yscale("symlog")
    ax.set_xlabel("Adam epoch"); ax.set_ylabel("loss")
    ax.set_title("Training curves"); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(history["lambda_pde"], color="tab:green")
    ax.set_xlabel("Adam epoch"); ax.set_ylabel(r"$\lambda_{pde}$")
    ax.set_title("Adaptive PDE-loss weight (gradient-norm balancing)")

    fig.tight_layout()
    fig.savefig(outdir / "results.png", dpi=160)
    print(f"Saved figure to {outdir / 'results.png'}")


# --------------------------------------------------------------------------
# 9. CLI
# --------------------------------------------------------------------------

def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["synthetic", "csv"], default="synthetic")
    p.add_argument("--potential", choices=["double_well", "ornstein_uhlenbeck"],
                   default="double_well")
    p.add_argument("--csv", dest="csv_path", default=None)
    p.add_argument("--column", dest="csv_column", default="value")
    p.add_argument("--n-steps", type=int, default=20000)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--adam-epochs", type=int, default=2000)
    p.add_argument("--lbfgs-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lambda-reg", type=float, default=1e-4)
    p.add_argument("--lambda-pde-floor", type=float, default=0.02,
                    help="lower bound on the adaptively-balanced lambda_pde")
    p.add_argument("--grad-clip-norm", type=float, default=5.0,
                    help="per-network Adam gradient-norm clip (safety net against spikes)")
    p.add_argument("--pde-momentum", type=float, default=0.95,
                    help="EMA momentum for gradient-norm lambda_pde balancing")
    p.add_argument("--siren-first-omega0", type=float, default=30.0)
    p.add_argument("--siren-hidden-omega0", type=float, default=30.0)
    p.add_argument("--rar-every", type=int, default=200,
                    help="epochs between residual-based adaptive refinement rounds")
    p.add_argument("--rar-pool-size", type=int, default=2000,
                    help="candidate pool size sampled each RAR round")
    p.add_argument("--rar-add-points", type=int, default=100,
                    help="highest-residual candidates kept as collocation points")
    p.add_argument("--rar-pad-frac", type=float, default=0.15,
                    help="fraction of the data range to pad the RAR candidate domain by")
    p.add_argument("--outdir", default="figures")
    args = p.parse_args()
    return Config(
        mode=args.mode, potential=args.potential, csv_path=args.csv_path,
        csv_column=args.csv_column, n_steps=args.n_steps, dt=args.dt, seed=args.seed,
        hidden=args.hidden, depth=args.depth, adam_epochs=args.adam_epochs,
        lbfgs_steps=args.lbfgs_steps, batch_size=args.batch_size, lr=args.lr,
        lambda_reg=args.lambda_reg, lambda_pde_floor=args.lambda_pde_floor,
        grad_clip_norm=args.grad_clip_norm, pde_momentum=args.pde_momentum,
        siren_first_omega0=args.siren_first_omega0, siren_hidden_omega0=args.siren_hidden_omega0,
        rar_every=args.rar_every, rar_pool_size=args.rar_pool_size,
        rar_add_points=args.rar_add_points, rar_pad_frac=args.rar_pad_frac,
        outdir=args.outdir,
    )


def main():
    cfg = parse_args()
    d1_net, d2_net, x_raw, mu, sigma, history, truth, kde, x_rar = train(cfg)
    evaluate_and_plot(cfg, d1_net, d2_net, x_raw, mu, sigma, history, truth, kde, x_rar)


if __name__ == "__main__":
    main()

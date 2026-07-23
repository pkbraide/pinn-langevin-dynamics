# Physics-Informed Neural Estimation of Langevin Dynamics from Scalar Time Series

**A Kramers–Moyal / Fokker–Planck neural estimator, trained with a hybrid maximum-likelihood + PDE-residual loss and a two-stage Adam → L-BFGS optimizer.**

---

## Abstract

Many scalar time series encountered in physics, climate science, neuroscience,
and quantitative finance — a turbulent velocity component, an EEG channel, a
stock index — are usefully modeled not as arbitrary sequences but as
observations of an underlying **continuous-time Markov (diffusion) process**.
If that process is Markovian, its transition statistics are, under mild
conditions, exactly described by a **Fokker–Planck equation** whose
coefficients (drift $D^{(1)}$ and diffusion $D^{(2)}$) can in principle be
estimated directly from data. This repository implements a **physics-informed
neural network (PINN)** that learns $D^{(1)}_\theta(x)$ and $D^{(2)}_\theta(x)$
as two small MLPs, trained with a composite loss that combines

1. a maximum-likelihood fit to the observed transitions, and
2. an unsupervised residual of the **stationary Fokker–Planck equation**,
   evaluated purely from the network's own automatic derivatives —

optimized with Adam followed by a full-batch L-BFGS quasi-Newton refinement,
with the relative weight of the two loss terms rebalanced adaptively during
training. This is the same mathematical object (the Kramers–Moyal / Fokker–
Planck framework) used by the stochastic-data-analysis line of research at the
**Max Planck Institute for Dynamics and Self-Organization** (Joachim Peinke's
group) to extract effective Langevin equations from turbulence, wind-energy,
and financial time series — the neural, physics-informed estimator here is a
modern re-instrumentation of that classical nonparametric methodology.

---

## 1. Problem Setting

We observe a scalar time series $x_0, x_1, \dots, x_N$ sampled at fixed
spacing $\Delta t$, assumed to be a discretization of a continuous-time
stochastic (Markov, diffusion) process $X_t$. We model $X_t$ as the solution
of an **Itô stochastic differential equation** (a Langevin equation):

$$
\mathrm{d}X_t \;=\; D^{(1)}(X_t)\,\mathrm{d}t \;+\; \sqrt{2\,D^{(2)}(X_t)}\;\mathrm{d}W_t,
\tag{1}
$$

where $W_t$ is a standard Wiener process, $D^{(1)}(x)$ is the **drift**
(deterministic relaxation) field, and $D^{(2)}(x) > 0$ is the **diffusion**
(local noise intensity) field. Both are treated as *unknown functions of
state* — this is a nonparametric system-identification problem, not a
parameter-fitting problem for an assumed functional form.

---

## 2. From a Markov Time Series to the Kramers–Moyal Expansion

For any Markov process, the conditional moments of an increment

$$
M^{(n)}(x, \tau) \;=\; \mathbb{E}\!\left[\, (X_{t+\tau}-X_t)^n \;\middle|\; X_t = x \,\right]
$$

define the **Kramers–Moyal coefficients**

$$
D^{(n)}(x) \;=\; \lim_{\tau \to 0} \frac{1}{n!\,\tau}\, M^{(n)}(x,\tau).
\tag{2}
$$

Expanding the Chapman–Kolmogorov equation for the transition density
$p(x,t\mid x',t')$ in powers of these coefficients yields the
**Kramers–Moyal expansion** for the evolution of the one-time probability
density $p(x,t)$:

$$
\frac{\partial p(x,t)}{\partial t} \;=\; \sum_{n=1}^{\infty}
\left(-\frac{\partial}{\partial x}\right)^{n} \Big[ D^{(n)}(x)\, p(x,t) \Big].
\tag{3}
$$

This is exact and, in general, contains infinitely many terms.

### Pawula's theorem and truncation

**Pawula's theorem** states that if any even-order coefficient $D^{(2k)}$,
$k>1$, vanishes identically, then *all* coefficients $D^{(n)}$, $n \ge 3$,
vanish identically as well — the expansion either truncates exactly at second
order, or contains infinitely many nonzero terms. In practice one checks
(e.g. via the finite-$\tau$ estimator in Section 4.2) that $D^{(4)}(x)
\approx 0$ within statistical error; when this holds, truncating (3) at
$n=2$ is not an approximation but an *exact* description of the process, and
it is precisely the Fokker–Planck equation:

$$
\frac{\partial p(x,t)}{\partial t} \;=\;
-\frac{\partial}{\partial x}\Big[D^{(1)}(x)\,p(x,t)\Big]
\;+\;
\frac{\partial^2}{\partial x^2}\Big[D^{(2)}(x)\,p(x,t)\Big].
\tag{4}
$$

Equation (4) is the Fokker–Planck (forward Kolmogorov) equation associated
with the Langevin SDE (1); the two descriptions are mathematically
equivalent (Itô calculus / Risken, 1996).

### The stationary constraint used as the physics-informed residual

If the process has reached (or is assumed to be near) a stationary regime,
$\partial p / \partial t = 0$, and (4) reduces to an **ODE constraint** that
$D^{(1)}$, $D^{(2)}$, and the stationary density $p_{\mathrm{st}}(x)$ must
satisfy jointly:

$$
\frac{\mathrm{d}}{\mathrm{d}x}\Big[D^{(1)}(x)\, p_{\mathrm{st}}(x)\Big]
\;=\;
\frac{\mathrm{d}^2}{\mathrm{d}x^2}\Big[D^{(2)}(x)\, p_{\mathrm{st}}(x)\Big].
\tag{5}
$$

This is the equation enforced as a **physics-informed residual** in Section
6.2: unlike a classical PINN solving a PDE with *known* coefficients for an
*unknown* field, here the coefficients themselves ($D^{(1)}_\theta,
D^{(2)}_\theta$) are the unknowns, and $p_{\mathrm{st}}$ is estimated
directly from the data via kernel density estimation (Section 6.2).

---

## 3. Statistical Estimation of $D^{(1)}, D^{(2)}$

### 3.1 Short-time propagator and the data likelihood

For small $\tau = \Delta t$, the Euler–Maruyama discretization of (1) gives

$$
X_{t+\tau} \;=\; X_t + D^{(1)}(X_t)\,\tau + \sqrt{2 D^{(2)}(X_t)\,\tau}\;\; \xi_t,
\qquad \xi_t \sim \mathcal{N}(0,1),
$$

so the short-time transition density is, to weak order $\mathcal{O}(\tau)$,
Gaussian:

$$
p_\tau\big(x_{t+\tau} \mid x_t\big) \;\approx\;
\mathcal{N}\!\Big(x_t + D^{(1)}(x_t)\,\tau,\;\; 2\,D^{(2)}(x_t)\,\tau\Big).
\tag{6}
$$

Given the $N$ observed transitions $(x_i, x_{i+1})$, the negative
log-likelihood under (6) is

$$
\mathcal{L}_{\text{data}}(\theta) \;=\;
\frac{1}{N}\sum_{i=1}^{N}
\left[
\frac{1}{2}\log\!\Big(4\pi\, D^{(2)}_\theta(x_i)\, \tau\Big)
+
\frac{\big(x_{i+1} - x_i - D^{(1)}_\theta(x_i)\,\tau\big)^2}{4\, D^{(2)}_\theta(x_i)\,\tau}
\right].
\tag{7}
$$

Minimizing (7) over $\theta$ is exactly maximum-likelihood estimation of the
drift and diffusion fields under the local-Gaussian (Euler–Maruyama)
approximation — this is `nll_loss` in `pinn_langevin.py`.

### 3.2 Empirical (binned) Kramers–Moyal estimator — baseline / diagnostic

As a classical, network-free baseline we also compute the standard binned
estimator directly from definition (2) at finite $\tau=\Delta t$:

$$
\widehat{D}^{(1)}(x) \approx \frac{1}{\tau}\, \mathbb{E}\big[X_{t+\tau}-X_t \mid X_t \in \text{bin}(x)\big],
\qquad
\widehat{D}^{(2)}(x) \approx \frac{1}{2\tau}\, \mathbb{E}\big[(X_{t+\tau}-X_t)^2 \mid X_t \in \text{bin}(x)\big].
$$

This is noisy (particularly in sparsely sampled bins) but consistent, and is
plotted alongside the neural estimate as a sanity check (`empirical_kramers_moyal`).

---

## 4. Physics-Informed Neural Parameterization

$D^{(1)}_\theta$ and $D^{(2)}_\theta$ are independent MLPs
($\mathbb{R} \to \mathbb{R}$, `Tanh` activations, depth/width configurable):

$$
D^{(1)}_\theta(x) = f_{\theta_1}(x), \qquad
D^{(2)}_\theta(x) = \operatorname{softplus}\big(f_{\theta_2}(x)\big) + \varepsilon.
$$

The `softplus` output head on $D^{(2)}_\theta$ is not a modeling nicety — it
enforces the **physical well-posedness constraint** $D^{(2)}(x) > 0$
required for (1) and (4) to define a valid diffusion process; without it,
nothing in the loss otherwise prevents the optimizer from exploring
non-physical negative-diffusion regions.

---

## 5. The Composite Loss Functional

### 5.1 Total loss

$$
\mathcal{L}(\theta) \;=\;
\underbrace{\mathcal{L}_{\text{data}}(\theta)}_{\text{Euler--Maruyama NLL, Eq.\,7}}
\;+\;
\lambda_{\text{pde}}\,\underbrace{\mathcal{L}_{\text{pde}}(\theta)}_{\text{stationary FPE residual}}
\;+\;
\lambda_{\text{reg}}\,\underbrace{\mathcal{L}_{\text{reg}}(\theta)}_{\text{Sobolev }H^1\text{ smoothness}}.
\tag{8}
$$

### 5.2 The physics residual $\mathcal{L}_{\text{pde}}$

Let $\hat p(x)$ be a kernel density estimate of the stationary density built
from the data (Section 5.3). Define the residual of the stationary
Fokker–Planck equation (5):

$$
R_\theta(x) \;=\;
\frac{\mathrm{d}}{\mathrm{d}x}\Big[D^{(1)}_\theta(x)\,\hat p(x)\Big]
\;-\;
\frac{\mathrm{d}^2}{\mathrm{d}x^2}\Big[D^{(2)}_\theta(x)\,\hat p(x)\Big].
$$

Expanding both derivatives using the product rule (with
$\hat p'=\hat p \cdot \widehat{(\log p)}'$, and analogously for the second
derivative) gives an expression entirely in terms of $D^{(1)}_\theta,
D^{(2)}_\theta$, their $x$-derivatives (obtained by `torch.autograd.grad`
with `create_graph=True`, i.e. differentiating the network with respect to
its own input, twice), and the *fixed, precomputed* quantities $\hat p$,
$(\log \hat p)'$, $(\log \hat p)''$:

$$
R_\theta(x) =
\underbrace{D_1'\hat p + D_1 \hat p (\log \hat p)'}_{\text{drift term}}
\;-\;
\underbrace{\Big[D_2''\hat p + 2D_2'\hat p(\log \hat p)' + D_2\hat p\big((\log \hat p)'^2+(\log \hat p)''\big)\Big]}_{\text{diffusion term}}.
$$

The physics loss is the empirical $L^2(\hat p\,\mathrm dx)$ norm of the
residual, Monte-Carlo estimated by evaluating $R_\theta$ at the data points
themselves (which are already samples from $p$, so a plain average is the
correct importance-sampled estimator):

$$
\mathcal{L}_{\text{pde}}(\theta) \;=\; \mathbb{E}_{x \sim \hat p}\big[R_\theta(x)^2\big]
\;\approx\; \frac{1}{|B|}\sum_{x_i \in B} R_\theta(x_i)^2.
$$

This term requires **no labels** — it is a pure autograd-derived consistency
penalty between the two learned fields and the empirical stationary density,
exactly the "physics-informed" ingredient of Raissi, Perdikaris & Karniadakis
(2019), specialized to a Fokker–Planck constraint whose right-hand side is
data-derived rather than hand-specified.

### 5.3 Estimating $\hat p$, $(\log \hat p)'$, $(\log \hat p)''$ via Gaussian KDE

A Gaussian kernel density estimate over landmark points $\{x_j\}_{j=1}^M$
(a bounded random subsample of the data, for $\mathcal{O}(M)$ rather than
$\mathcal{O}(N^2)$ cost) with Silverman bandwidth $h$:

$$
\hat p(x) = \frac{1}{M h \sqrt{2\pi}} \sum_{j=1}^{M} \exp\!\left(-\frac{(x-x_j)^2}{2h^2}\right).
$$

Writing $Z(x) = \sum_j \exp(-\tfrac{(x-x_j)^2}{2h^2})$, closed-form
expressions for $Z'$, $Z''$ follow from differentiating the Gaussian kernel,
and

$$
(\log \hat p)'(x) = \frac{Z'(x)}{Z(x)}, \qquad
(\log \hat p)''(x) = \frac{Z''(x)}{Z(x)} - \left(\frac{Z'(x)}{Z(x)}\right)^{2}.
$$

These are computed once (in closed form, not via autograd — `GaussianKDE.log_prob_and_derivs`)
and held fixed (`.detach()`) while training $\theta$; only $D^{(1)}_\theta,
D^{(2)}_\theta$ and their derivatives are part of the optimized computation
graph inside $\mathcal{L}_{\text{pde}}$.

**A note on normalization.** The multiplicative normalizing constant
$1/(Mh\sqrt{2\pi})$ is an *additive* constant in $\log \hat p$, and therefore
cancels exactly in $(\log \hat p)'$ and $(\log \hat p)''$ — but it does
**not** cancel in $\hat p$ itself, which enters $\mathcal{L}_{\text{pde}}$
multiplicatively. Omitting it (i.e. using the unnormalized kernel sum $Z$ in
place of $\hat p$) inflates the residual, and hence its gradient with
respect to $\theta$, by orders of magnitude relative to $\mathcal{L}_{\text{data}}$'s
gradient — in early development of this codebase, exactly this omission
caused the physics loss to dominate training and collapse $D^{(2)}_\theta$
toward zero (see Section 8, *Known limitations*, for the broader
bias-variance issue this points to).

### 5.4 Sobolev smoothness regularizer

$$
\mathcal{L}_{\text{reg}}(\theta) = \mathbb{E}_x\Big[ \big(D^{(1)\prime}_\theta(x)\big)^2 + \big(D^{(2)\prime}_\theta(x)\big)^2\Big],
$$

an $H^1$ penalty on the learned fields, guarding against the
high-frequency, non-physical wiggles that unconstrained per-point MLE
fitting on finite noisy data can otherwise produce.

---

## 6. Optimization

Training proceeds in **two mathematically distinct stages**.

### 6.1 Stage 1 — Adam (stochastic, first-order, robust to a rough landscape)

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2,
$$
$$
\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t},
\qquad
\theta_t = \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

Adam is used first because the composite loss surface is highly non-convex
and its curvature is poorly conditioned early in training (softplus
saturation, KDE-derivative sensitivity); Adam's per-parameter adaptive step
size is robust to this without requiring an explicit Hessian estimate.

### 6.2 Adaptive loss balancing (gradient-norm heuristic)

Fixed loss weights are brittle: if $\lambda_{\text{pde}}$ is too large early
in training, $\mathcal{L}_{\text{pde}}$'s gradient can dominate
$\mathcal{L}_{\text{data}}$'s and pull $\theta$ away from a good
maximum-likelihood fit (this was observed empirically in this repository's
own development — see Section 8). Following the gradient-norm balancing idea
of Wang, Teng & Perdikaris (2021), we recompute, every `rebalance_every`
steps, the ratio of gradient norms with respect to the *shared* parameters
$\theta$:

$$
r_t = \frac{\big\lVert \nabla_\theta \mathcal{L}_{\text{data}} \big\rVert_2}
{\big\lVert \nabla_\theta \mathcal{L}_{\text{pde}} \big\rVert_2 + \epsilon},
\qquad
\lambda_{\text{pde}} \leftarrow \beta_{\text{ema}}\,\lambda_{\text{pde}} + (1-\beta_{\text{ema}})\,\min(r_t,\, \lambda_{\text{pde}}^{\max}),
$$

with an explicit cap $\lambda_{\text{pde}}^{\max}$. The cap encodes a
deliberate modeling choice made explicit here rather than left implicit: in
this *data-rich* regime (thousands of transitions are observed directly),
the Fokker–Planck residual should act as a **consistency regularizer** on top
of the likelihood fit, not as a competing objective allowed to dominate it —
the opposite regime from classical PDE-solving PINNs, where physics is
often the *only* source of signal.

### 6.3 Stage 2 — L-BFGS (deterministic, quasi-Newton, full-batch polish)

Once Adam has reached a good basin, a full-batch **L-BFGS** stage refines the
solution using curvature information. L-BFGS approximates the inverse
Hessian action $H_k \nabla \mathcal{L}(\theta_k)$ without ever forming
$H_k$ explicitly, via the **two-loop recursion** over the last $m$ secant
pairs $s_k = \theta_{k}-\theta_{k-1}$, $y_k = \nabla\mathcal{L}(\theta_k) -
\nabla\mathcal{L}(\theta_{k-1})$, which satisfy the **secant (quasi-Newton)
equation** $H_{k+1}\,y_k = s_k$:

$$
q \leftarrow \nabla\mathcal{L}(\theta_k); \quad
\text{for } i=k-1,\dots,k-m:\;\; \alpha_i = \rho_i s_i^\top q,\;\; q \leftarrow q - \alpha_i y_i,\quad \rho_i = \frac{1}{y_i^\top s_i}
$$
$$
r \leftarrow H_k^0\, q; \quad
\text{for } i=k-m,\dots,k-1:\;\; \beta = \rho_i y_i^\top r,\;\; r \leftarrow r + s_i(\alpha_i - \beta)
$$

giving the search direction $-r \approx -H_k\nabla\mathcal{L}(\theta_k)$,
combined with a **strong Wolfe line search** to guarantee sufficient
decrease and curvature conditions at each step. Because $\mathcal{L}$ is
smooth (all terms are compositions of `Tanh`/`softplus` MLPs and their
autograd derivatives) and $\theta$ is already near a local optimum after
Stage 1, L-BFGS converges to a far higher-precision stationary point per
step than Adam, at the cost of requiring full-batch, twice-differentiable
gradients — which is exactly what `fokker_planck_residual_loss` provides via
`create_graph=True`.

---

## 7. Repository Structure

```
pinn_langevin.py     # complete, self-contained implementation (data, model,
                      #   losses, KDE, training loop, plotting, CLI)
requirements.txt
figures/results.png   # produced by a training run (see below)
```

## 8. Usage

```bash
pip install -r requirements.txt

# Synthetic benchmark: double-well Langevin process with state-dependent
# (multiplicative) noise -- ground truth is known, so recovery can be
# checked directly.
python pinn_langevin.py --mode synthetic --potential double_well

# Ornstein-Uhlenbeck (linear drift, constant diffusion) sanity check
python pinn_langevin.py --mode synthetic --potential ornstein_uhlenbeck

# Real quantitative time series (e.g. a price index, a turbulence signal, an
# EEG channel) supplied as a single-column CSV:
python pinn_langevin.py --mode csv --csv data/my_series.csv --column value
```

Key hyperparameters (`python pinn_langevin.py --help` for the full list):
`--adam-epochs`, `--lbfgs-steps`, `--hidden`, `--depth`, `--lambda-reg`.
`lambda_pde_cap` and the EMA decay for adaptive rebalancing are set in the
`Config` dataclass.

### Results

A full run (`--n-steps 20000 --adam-epochs 2000` defaults) on the synthetic
double-well benchmark recovers both fields closely, including the correct
curvature and asymmetric tail behavior of the state-dependent diffusion,
while visibly smoothing the noisy binned empirical estimator:

![results](figures/results.png)

*Top row: learned $D^{(1)}_\theta$ (drift, left) and $D^{(2)}_\theta$
(diffusion, right) against the empirical Kramers–Moyal estimator and ground
truth. Bottom row: training curves for $\mathcal{L}_{\text{data}}$ and
(unweighted) $\mathcal{L}_{\text{pde}}$, and the adaptively rebalanced
$\lambda_{\text{pde}}$ trajectory.*

---

## 9. Known Limitations (and why they are left visible rather than hidden)

A model of this kind is only as trustworthy as its estimator diagnostics —
stating the failure modes explicitly is part of the methodology, not an
afterthought:

- **KDE second-derivative sensitivity.** $\mathcal{L}_{\text{pde}}$ depends
  on $(\log \hat p)''$, a second-derivative functional of a kernel density
  estimate — a classically high-variance, bandwidth-sensitive quantity. An
  overly large $\lambda_{\text{pde}}$ measurably biases $D^{(2)}_\theta$
  downward in this codebase's own ablations (Section 5.3); the adaptive cap
  in Section 6.2 mitigates but does not eliminate this. A principled next
  step is a **plug-in or cross-validated bandwidth selector** dedicated to
  the second-derivative term, distinct from the density-estimation
  bandwidth (undersmoothing is known to be required for stable derivative
  estimation; Wand & Jones, 1995).
- **Pawula validity is assumed, not tested by the model itself.** Truncation
  at $D^{(2)}$ is only exact if $D^{(4)} \equiv 0$; this script does not
  currently fit or test $D^{(3)}, D^{(4)}$ against the data (the classical
  diagnostic that would justify — or refute — the Fokker–Planck ansatz for a
  *given* dataset).
- **Finite-$\tau$ discretization bias.** Both the empirical estimator and the
  Euler–Maruyama likelihood (6) are defined at the sampling resolution
  $\Delta t$, not the $\tau \to 0$ limit in definition (2); for a coarsely
  sampled series this introduces a systematic bias correctable via the
  Ragwitz–Kantz extrapolation procedure (Ragwitz & Kantz, 2001), not
  implemented here.
- **Stationarity assumption.** Equation (5) assumes the process has reached
  (or is being locally approximated as) a stationary regime; genuinely
  non-stationary series (e.g. a trending financial index) would require
  retaining the $\partial p/\partial t$ term and estimating a time-dependent
  density, not just $p_{\mathrm{st}}(x)$.

---

## 10. Relation to Max Planck Institute Research

The Kramers–Moyal / Fokker–Planck framework used here is the analytical
backbone of a research program at the **Max Planck Institute for Dynamics
and Self-Organization** (Göttingen) on extracting stochastic evolution
equations directly from measured data — turbulent velocity increments, wind
energy time series, and (notably) financial index data, where the same
$D^{(1)}, D^{(2)}$ estimation machinery has been applied to markets under
the name of *econophysics* (Friedrich, Peinke & Renner, *Physical Review
Letters*, 2000). This project reframes that classical nonparametric
(binned) estimator as a physics-informed neural network: replacing histogram
bins with smooth, differentiable function approximators, and replacing
manual bandwidth/bin tuning with an autograd-driven PDE-consistency loss
and an adaptively balanced, two-stage (Adam + L-BFGS) optimizer. It is
intended as a self-contained demonstration that the physics-informed neural
network paradigm (Raissi, Perdikaris & Karniadakis, 2019) — usually
showcased on PDEs with known coefficients (Burgers', Navier–Stokes) — is
directly transferable to **stochastic system identification**, an area of
active methodological interest at the interface of statistical physics and
machine learning.

## 11. Possible Extensions

- Multivariate Fokker–Planck ($D^{(1)}: \mathbb{R}^d \to \mathbb{R}^d$,
  $D^{(2)}: \mathbb{R}^d \to \mathbb{R}^{d\times d}$ positive semi-definite),
  relevant to coupled turbulence/financial-market observables.
- Non-stationary $p(x,t)$ estimated with a time-conditioned KDE or a small
  normalizing flow, retaining the $\partial p/\partial t$ term in (4).
- Jump-diffusion extension: reinstating the $D^{(3)}, D^{(4)}$ terms of (3)
  to model non-Gaussian, heavy-tailed increments (Lévy-type noise), common
  in high-frequency financial data.
- Ragwitz–Kantz finite-$\tau$ bias correction for the empirical estimator,
  used as an additional supervisory signal.

## References

- H. Risken, *The Fokker-Planck Equation: Methods of Solution and
  Applications*, 2nd ed., Springer, 1996.
- R. Friedrich, J. Peinke, Ch. Renner, "How to Quantify Deterministic and
  Random Influences on the Statistics of the Foreign Exchange Market,"
  *Physical Review Letters* 84, 5224 (2000).
- M. Ragwitz, H. Kantz, "Indispensable Finite-Time Corrections for
  Fokker-Planck Equations from Time Series Data," *Physical Review Letters*
  87, 254501 (2001).
- M. Raissi, P. Perdikaris, G.E. Karniadakis, "Physics-informed neural
  networks: A deep learning framework for solving forward and inverse
  problems involving nonlinear partial differential equations," *Journal of
  Computational Physics* 378, 686-707 (2019).
- S. Wang, Y. Teng, P. Perdikaris, "Understanding and Mitigating Gradient
  Pathologies in Physics-Informed Neural Networks," *SIAM Journal on
  Scientific Computing* 43(5), A3055-A3081 (2021).
- M.P. Wand, M.C. Jones, *Kernel Smoothing*, Chapman & Hall, 1995.

# Foffano et al. (2023) — Conformal Off-Policy Evaluation in MDPs — Summary

**Citation:** Foffano, D., Russo, A., & Proutiere, A. (2023). Conformal Off-Policy Evaluation in Markov Decision Processes. *2023 62nd IEEE Conference on Decision and Control (CDC)*. DOI: 10.1109/CDC49753.2023.10383469.

## 1. Problem statement

Off-Policy Evaluation (OPE) in finite-horizon MDPs: estimate the cumulative reward of a **target policy** $\pi$ using historical data collected under a different **behavior policy** $\pi^b$, with **non-asymptotic coverage guarantees** (not just point estimates).

The output is a conformal interval $\hat{C}_n(x^{\text{test}})$ that contains the true value $V_H^\pi(x^{\text{test}})$ with prescribed probability $1-\alpha$.

**Key challenge:** Distribution shift — calibration data is drawn under $\pi^b$, but we want guarantees over the distribution induced by $\pi$.

## 2. Setup and notation

- MDP $M = \langle \mathcal{X}, \mathcal{A}, T, q, p, H \rangle$ — finite state/action spaces, transition $T(\cdot|x,a)$, reward $q(\cdot|x,a)$, initial state distribution $p$, horizon $H$.
- Trajectory: $\tau = \{x_1, a_1, r_1, \ldots, x_H, a_H, r_H\}$.
- Trajectory return: $y = \sum_{t=1}^H r_t$.
- Value function: $V_H^\pi(x) = \mathbb{E}_\pi\left[\sum_{t=1}^H r_t \mid x_1 = x\right]$.
- CP input/output: $X = x_1$ (initial state), $Y = V_H^\pi(X)$ (return).
- Datasets: training $\mathcal{D}_{tr}$ and calibration $\mathcal{D}_{cal}$, both collected under $\pi^b$.
- Target coverage: $1 - \alpha$.

**Assumption 1:** $P^\pi(\cdot|x) \ll P^{\pi^b}(\cdot|x)$ for all $x \in \mathcal{X}$, and $\mathcal{D}_{cal}$ provides $n$ i.i.d. samples $(X_i, Y_i) \sim P_{X,Y}^{\pi^b}$.

## 3. Weighted Conformal Prediction (the core machinery)

### Likelihood ratio

$$w(x, y) := \frac{dP_{X,Y}^\pi}{dP_{X,Y}^{\pi^b}}(x, y) = \frac{dP_{Y|X}^\pi}{dP_{Y|X}^{\pi^b}}(y|x)$$

The crucial identity (derived in Sec V-B) used for estimation:

$$w(x, y) = \mathbb{E}_{\tau \sim P_{\tau|X=x, Y=y}^{\pi^b}}\left[\frac{\prod_{t=1}^H \pi(a_t|x_t)}{\prod_{t=1}^H \pi^b(a_t|x_t)}\right]$$

### Weighted score distribution

Given calibration scores $V_i = s(X_i, Y_i)$, normalized weights are:

$$p_i^w(x, y) = \begin{cases} \dfrac{w(X_i, Y_i)}{\sum_{j=1}^n w(X_j, Y_j) + w(x, y)} & \text{if } i \leq n \\[6pt] \dfrac{w(x, y)}{\sum_{j=1}^n w(X_j, Y_j) + w(x, y)} & \text{if } i = n+1 \end{cases} \quad (2)$$

The shifted CDF of scores is:

$$\hat{F}_n^{x,y} := \sum_{i=1}^n p_i^w(x, y)\,\delta_{V_i} + p_{n+1}^w(x, y)\,\delta_\infty$$

### Standard conformalized set

$$\hat{C}_n(x) := \left\{ y \in \mathbb{R} : s(x, y) \leq \text{Quantile}_{1-\alpha}\left(\hat{F}_n^{x,y}\right) \right\} \quad (3)$$

**Coverage guarantee (Prop. 1):** Under Assumption 1, for any score $s$ and any $\alpha \in (0,1)$,
$$\mathbb{P}^{\pi^b, \pi}\left[Y \in \hat{C}_n(X)\right] \geq 1 - \alpha$$

**With estimated weights $\hat{w}$ (Prop. 2):** Define $\Delta_w = \tfrac{1}{2}\mathbb{E}^{\pi^b}|\hat{w}(X,Y) - w(X,Y)|$. Coverage degrades to $1 - \alpha - \Delta_w$.

## 4. Score functions

The choice of score function controls the **center and size** of $\hat{C}_n(x)$. Symmetric score functions center the interval around $\pi^b$'s value, which is wasteful when $\pi$ and $\pi^b$ differ.

The pre-training step (quantile regression) produces estimated quantiles $\hat{q}_{\alpha_{lo}}(x)$ and $\hat{q}_{\alpha_{hi}}(x)$ for the **behavior policy's return**, with $\alpha_{lo} = \alpha/2$, $\alpha_{hi} = 1 - \alpha/2$.

### Method 1 — Pinball (baseline, from [Taufiq et al. 2022])

Single symmetric score:
$$s(x, y) = \max\big(\hat{q}_{\alpha_{lo}}(x) - y,\; y - \hat{q}_{\alpha_{hi}}(x)\big) \quad (6)$$

Confidence set via Eq. (3). Yields a set centered at $(\hat{q}_{\alpha_{lo}}(x) + \hat{q}_{\alpha_{hi}}(x))/2$ — i.e., the median of $\pi^b$. **Symmetric, can be very wide.**

### Method 2 — Double Quantile (DQ) — paper's contribution

Two **asymmetric** scores:
$$s_0(x, y) = \hat{q}_{\alpha_{lo}}(x) - y, \qquad s_1(x, y) = y - \hat{q}_{\alpha_{hi}}(x)$$

with $V_{i,0} = \hat{q}_{\alpha_{lo}}(X_i) - Y_i$ and $V_{i,1} = Y_i - \hat{q}_{\alpha_{hi}}(X_i)$, and corresponding shifted CDFs $\hat{F}_{n,0}^{x,y}$, $\hat{F}_{n,1}^{x,y}$ (same construction as $\hat{F}_n^{x,y}$ but using $V_{i,0}$ resp. $V_{i,1}$).

Confidence set:
$$\hat{C}_n(x) = \left\{y : \hat{q}_{\alpha_{lo}}(x) - y \leq \text{Quantile}_{1-\alpha/2}(\hat{F}_{n,0}^{x,y})\right\} \cap \left\{y : y - \hat{q}_{\alpha_{hi}}(x) \leq \text{Quantile}_{1-\alpha/2}(\hat{F}_{n,1}^{x,y})\right\} \quad (7)$$

**Coverage (Prop. 3):** $\mathbb{P}^{\pi^b,\pi}[Y \in \hat{C}_n(X)] \geq 1 - \alpha$. Same guarantee as the symmetric version, but the interval can be off-center (asymmetric), which is better when $\pi \ne \pi^b$.

### Method 3 — Shifted Values (SV) with Double Quantile — paper's contribution

Trivial score function: $s(x, y) = y$. Then combine with double-quantile idea:

$$\hat{C}_n(x) = \hat{C}_{n,0}(x) \cap \hat{C}_{n,1}(x) \quad (10)$$

where
- $\hat{C}_{n,0} = \{y \in \mathbb{R} : y \geq \text{Quantile}_{\alpha/2}(\hat{F}_n^{x,y})\}$
- $\hat{C}_{n,1} = \{y \in \mathbb{R} : y \leq \text{Quantile}_{1-\alpha/2}(\hat{F}_n^{x,y})\}$

Intuition: directly reweight the empirical distribution of behavior-policy returns to approximate the target-policy return distribution, then take the central $(1-\alpha)$ band. Propositions 3 and 4 also apply.

## 5. Estimating the likelihood ratio $w(x, y)$

Three options. **The empirical estimator is what the paper uses in experiments.**

### Option A — Monte-Carlo (does not work in MDPs)

Estimate $(\hat{T}, \hat{q})$ from $\mathcal{D}_{tr}$ via MLE, then simulate $h$ trajectories under $\pi$ and $\pi^b$ from $x$ and count matches:

$$\hat{w}(x, y) = \frac{(1/h)\sum_{k=1}^h \mathbf{1}\{y = \sum_{t=1}^H r_t^{(k)}\}}{(1/h)\sum_{k=1}^h \mathbf{1}\{y = \sum_{t=1}^H r_t^{(k)'}\}} \quad (11)$$

Indicator is 0 most of the time → impractical for MDPs.

### Option B — Empirical estimator (recommended for finite spaces)

Requires finite $\mathcal{X}, \mathcal{Y}$. Directly average the trajectory-wise importance ratio over training trajectories sharing $(x_1, \sum_t r_t) = (x, y)$:

$$\hat{w}(x, y) = \frac{1}{N(x, y)} \sum_{\tau^i \in \mathcal{D}_{tr}(x, y)} \frac{\prod_{t=1}^H \pi(a_t^{(i)} | x_t^{(i)})}{\prod_{t=1}^H \pi^b(a_t^{(i)} | x_t^{(i)})} \quad (13)$$

where $\mathcal{D}_{tr}(x, y) = \{\tau^i \in \mathcal{D}_{tr} : x_1^{(i)} = x,\; \sum_t r_t^{(i)} = y\}$ and $N(x,y) = |\mathcal{D}_{tr}(x,y)|$.

**Concentration (Prop. 5):** If the per-trajectory ratio is bounded in $[m, M]$, then for $\min_{x,y} N(x,y) \geq \frac{(M-m)^2}{2\varepsilon^2}\ln\frac{2|\mathcal{X}||\mathcal{Y}|}{\delta}$,
$$\mathbb{P}[|\hat{w}(X,Y) - w(X,Y)| > \varepsilon] < \delta, \qquad \Delta_w \leq \frac{(M-m)|\mathcal{X}||\mathcal{Y}|\sqrt{\pi}}{2\sqrt{2 \min_{x,y} N(x,y)}}$$

For $(\epsilon, \epsilon^b)$-greedy policies that share the deterministic backbone $\hat\pi$:
$$M^{1/H} = \max\left(\frac{\epsilon}{\epsilon^b},\; \frac{(1-\epsilon) + \epsilon/|\mathcal{A}|}{(1-\epsilon^b) + \epsilon^b/|\mathcal{A}|}\right), \quad m^{1/H} = \min\left(\frac{\epsilon}{\epsilon^b},\; \frac{(1-\epsilon) + \epsilon/|\mathcal{A}|}{(1-\epsilon^b) + \epsilon^b/|\mathcal{A}|}\right)$$

### Option C — Gradient method (function approximation)

$w$ minimizes the MSE:
$$\min_f \mathbb{E}_{(X,Y,\tau) \sim P^{\pi^b}_{X,Y,\tau}}\left[\left(\frac{\prod_{t=1}^H \pi(a_t|x_t)}{\prod_{t=1}^H \pi^b(a_t|x_t)} - f(X,Y)\right)^2\right] \quad (14)$$

Empirical risk over $\mathcal{D}_{tr}$:
$$\frac{1}{m} \sum_{\tau^i \in \mathcal{D}_{tr}} \left(\frac{\prod_{t=1}^H \pi(a_t^{(i)}|x_t^{(i)})}{\prod_{t=1}^H \pi^b(a_t^{(i)}|x_t^{(i)})} - f_\theta\left(x_1^{(i)},\, \sum_{t=1}^H r_t^{(i)}\right)\right)^2$$

Suffers from very high variance for large $H$ when $\pi$ and $\pi^b$ differ; the regressor often collapses to $f \equiv 0$.

## 6. Algorithm 1 — Conformal Off-Policy Evaluation in MDPs

```
Input: D_tr, D_cal, target coverage α, policies (π^b, π),
       score function s, test input x_test

1. Use D_tr to:
   a. Train quantile regressors q̂_{α/2}(x), q̂_{1-α/2}(x)
      on the behavior-policy returns
      (e.g., 2-layer MLP, 64 hidden units, ReLU,
       trained via pinball loss).
   b. Estimate ŵ(x, y) using Eq. (13) [empirical] or
      Eq. (14) [gradient].

2. For each calibration sample (X_i, Y_i) in D_cal,
   compute the score(s) V_i (or V_{i,0}, V_{i,1}).

3. Form the weighted CDF F̂_n^{x,y} from D_cal scores
   using normalized weights p_i^w (Eq. 2).

4. Build Ĉ_n(x_test) using one of:
    - Eq. (3)  for pinball
    - Eq. (7)  for double-quantile (DQ)
    - Eq. (10) for shifted-values + double-quantile (SV)

Return: Ĉ_n(x_test)
```

## 7. Implementation tips from the experiments

Inventory MDP setup ($N=10$, $k=1$, $c=2$, $z=2$, $p=4$, $\lambda=10$, second instance: $k=3$, $\lambda=6$):

- $\pi^*$ computed via discounted infinite-horizon value iteration with $\gamma = 0.99$.
- Both $\pi$ and $\pi^b$ are $\epsilon$-greedy w.r.t. $\pi^*$. Paper sweeps $\epsilon \in [0.15, 0.65]$ with fixed $\epsilon^b = 0.4$.
- Quantile networks: 2 hidden layers × 64 nodes, ReLU, trained by quantile (pinball) regression.
- Target coverage in experiments: $1 - \alpha = 0.90$.
- 30 runs averaged; intervals evaluated at 2000 sampled $x^{\text{test}}$ per run.
- Horizons tested: $H \in \{20, 40\}$.

**Practical takeaways:**
- The empirical estimator (Option B) is the most reliable choice for finite state/return spaces.
- The double-quantile method shifts the interval as $\pi$ moves away from $\pi^b$ — much smaller than pinball for differing policies.
- The shifted-values method (SV) is the most aggressive at re-centering and tends to be the most efficient when policies differ significantly.
- The QIS-Bootstrap baseline collapses (loses coverage) at $H = 40$ as $\pi$ moves away from $\pi^b$.
- Likelihood-ratio variance grows roughly geometrically in $H$ (see scaling of $M-m$); be cautious with large horizons.
- For continuous returns, bin them into a finite $\mathcal{Y}$ before applying the empirical estimator, or fall back to the gradient method.

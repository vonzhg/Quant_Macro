# Unified Value Function Iteration Algorithm
## Stochastic Neoclassical Growth Model

**Objective:** Solve for the Value Function $V(k, z)$ and Policy Functions $c(k, z), l(k, z), k'(k, z)$ by iterating on the Bellman operator until convergence, utilizing a grid refinement strategy to maximize computational efficiency.

---

### Phase 1: Global Configuration

#### 1.1 Benchmark Parameters
Initialize the following model constants:
* **Preferences:** $\beta = 0.9896$, $\tau = 2.0$, $\theta = 0.357$
* **Technology:** $\alpha = 0.4$, $\delta = 0.0196$
* **Stochastic Process:** $\rho = 0.95$, $\sigma = 0.007$

#### 1.2 Functional Definitions
Define the core helper functions required for the Bellman update:
* **Utility:** $u(c, l) = \frac{(c^{\theta}(1-l)^{1-\theta})^{1-\tau}}{1-\tau}$
* **Production:** $f(k, l, z) = e^z k^{\alpha} l^{1-\alpha}$
* **Budget Constraint (Consumption):** $c(k, k', l, z) = f(k, l, z) + (1-\delta)k - k'$
* **Static FOC (Labor):** The equation that determines optimal labor $l$ for a fixed transition $(k \to k')$:
	$$(1-\alpha)e^z k^{\alpha} l^{-\alpha} (1-l) - \frac{1-\theta}{\theta} c(k, k', l, z) = 0$$

---

### Phase 2: Initialization

#### 2.1 Productivity Grid ($G_z$)
* Construct $G_z = \{z_1, \dots, z_{N_z}\}$ and transition matrix $\Pi$ using Tauchen’s method.
* *Standard size:* $N_z = 40$.

#### 2.2 Capital Grid Hierarchy ($G_k$)
Define two grid resolutions for the refinement strategy:
* **Coarse Grid ($G_{k}^{coarse}$):** $\approx 8,000$ points (Log-spaced or clustered near steady state).
* **Fine Grid ($G_{k}^{fine}$):** $\approx 25,000$ points (or up to 1,000,000 effective points via interpolation).
* **Current Grid State:** Set `CurrentGrid` = $G_{k}^{coarse}$.

#### 2.3 Value Function Guess ($V_0$)
* Initialize $V(k, z)$ for all points in `CurrentGrid` $\times G_z$.
* **Initial Value:** $V(k, z) = \frac{(c_{ss}^{\theta}(1-l_{ss})^{1-\theta})^{1-\tau}}{(1-\tau)(1-\beta)}$ (Steady State Utility).

---

### Phase 3: The Unified Iteration Loop

**Loop Variable:** `IterationCount` $n = 0$
**Refinement Flag:** `GridIsFine` = False

**Repeat** until `Converged` is True **AND** `GridIsFine` is True:

#### Step 3.1: The Bellman Update
For each productivity node $j = 1 \dots N_z$:
  For each capital node $i = 1 \dots N_k$ (in `CurrentGrid`):

1.  **Grid Search (Bracketing):**
	* Iterate through candidate next-period capital $k' \in$ `CurrentGrid`.
	* **Sub-routine: Solve Static Labor ($l^*$):**
		* For the current candidate triplet $(k_i, z_j, k')$, find $l^*$ that solves the **Static FOC** equation (using Newton's method).
		* *Constraint:* Ensure $l^* \in (0, 1)$.
	* **Calculate Value:**
		$$v_{candidate} = u(c(k_i, k', l^*, z_j), l^*) + \beta \sum_{r=1}^{N_z} \pi_{j,r} V_n(k', z_r)$$
	* **Exploit Concavity:** If $v_{candidate}$ decreases compared to the previous candidate, stop. The optimum is bracketed by the previous two grid points $[k_{s-1}, k_s]$.

2.  **Continuous Refinement (Optimization):**
	* Maximize the RHS of the Bellman equation with respect to $k'$ over the continuous interval $[k_{s-1}, k_s]$ found in the grid search.
	* **Interpolation:** Evaluate expected future value $E[V(k')]$ using interpolation (Linear or Spline) on the discrete $V_n$ array.
	* **Result:** Store $V_{n+1}(k_i, z_j)$ and policy $k'(k_i, z_j)$.

#### Step 3.2: Convergence Check
* Compute the supremum norm:
	$$\epsilon = \max_{i,j} \left| \frac{V_{n+1}(k_i, z_j) - V_n(k_i, z_j)}{V_n(k_i, z_j)} \right|$$
* **Threshold:** Tolerance = $1.0 \times 10^{-8}$.

#### Step 3.3: Refinement Logic
* **If $\epsilon >$ Tolerance:**
	* $V_n \leftarrow V_{n+1}$
	* $n \leftarrow n + 1$
	* *Continue Loop (Go to Step 3.1)*

* **If $\epsilon \le$ Tolerance (Converged):**
	* **Case A: Current Grid is Coarse (`GridIsFine` == False)**
		1.  **Upgrade:** Generate $G_{k}^{fine}$.
		2.  **Interpolate:** Populate $V_{new}$ on $G_{k}^{fine}$ by interpolating the converged $V_n$ from $G_{k}^{coarse}$.
		3.  **Switch:** Set `CurrentGrid` = $G_{k}^{fine}$, $V_n = V_{new}$.
		4.  **Set Flag:** `GridIsFine` = True.
		5.  **Reset:** $\epsilon = \infty$ (Force re-convergence on new grid).
		6.  *Continue Loop (Go to Step 3.1)*
	
	* **Case B: Current Grid is Fine (`GridIsFine` == True)**
		* **TERMINATE.** The algorithm has successfully converged on the high-resolution grid.

---

### Phase 4: Output Generation

Upon termination, return:
1.  **Value Function:** $V(k, z)$
2.  **Policy Functions:**
	* $k'(k, z)$ (Next period capital)
	* $l(k, z)$ (Derived from Static FOC using optimal $k'$)
	* $c(k, z)$ (Derived from Resource Constraint)
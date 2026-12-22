# PINN Saddle Points: Loss Landscape Geometry

Research code investigating the **loss landscape geometry of Physics-Informed Neural Networks (PINNs)**, with focus on saddle points, symmetry-induced critical point manifolds and bifurcation points. The central point is that domain isometries of the PDE problem induce rich symmetry structure in the PINN loss landscape, describing observed optimization failures and guiding algorithmic improvements.

![](results/poisson_2d_epsilon_breaking/fig_01.png)


The above shows flat directions in the loss landscape at a critical point $\theta_c$ found for a PINN solving a BVP with a rotationally symmetric source. Axes show loss landscape along two directions: along input weight vector of found critical point and along nth eigenvector of hessian of loss.

The above results show flat directions in loss landscape, straight ones which correspond to redundancy in the neural network and disk which corresponds to rotational symmetry of the BVP source, data and operator terms.

---

## Running Experiments

All experiments are runnable from `main.py`. Results are saved to `results/`.

```bash
# Run all experiments (use python3.11 or whichever Python has torch)
python main.py

# Run a specific experiment
python main.py --exp poisson_critical_points

# List available experiments
python main.py --list

# Skip computationally expensive MEP experiments
python main.py --skip-mep
```

---

## Experiments

### 1. Poisson Critical Points and PCA (`poisson_critical_points`)
**File:** `experiments/poisson_critical_points.py`

Finds 15 critical points of the asymmetric 1D Poisson PINN loss from varied initializations (0–1400 GD steps before Newton). Produces:
- Newton convergence curves (coloured by GD pretraining length)
- All critical point functions overlaid with the true solution
- 10 fresh GD trajectories projected into 2D functional PCA space, with critical points as attractors

**Output:** 3 figures

---

### 2. 2D Unit-Disk Poisson Saddles (`poisson_2d`)
**File:** `experiments/poisson_2d.py`

Solves the 2D Poisson problem u_xx + u_yy + 4 = 0 on the unit disk (exact solution u* = 1 − x² − y²). Finds two independent saddle points via GD + Newton from different seeds; displays them as density plots alongside the exact solution.

**Output:** 1 figure (3-panel)

---

### 3. 2D Poisson SO(2) Rotation Orbit (`poisson_2d_rotation`)
**File:** `experiments/poisson_2d_rotation.py`

The unit-disk Poisson problem is SO(2)-invariant, so the parameter-space map Φ_φ: W₁ → W₁R_{−φ} maps any saddle θ_c onto an entire circle of saddles. The orbit lies in a 2D plane spanned by:
- **v₁** ∝ flatten(W₁) — radial direction from the orbit centre
- **v₂** ∝ flatten(W₁J), J = [[0,1],[−1,0]] — tangential, 90°-rotated W₁

A density plot of log(1+‖∇L(θ)‖) is computed over a grid in the (v₁, v₂) plane (centred at θ_centre = (W₁=0, b₁, W₂, b₂)). The SO(2) orbit Φ_φ(θ_c) forms a circle of radius R = ‖W₁‖_F where ‖∇L‖ ≈ 0, visible as a dark ring in the density map.

**Output:** 1 figure (density map with annotated ring)

---

### 4. 2D Poisson Epsilon Symmetry Breaking: Hessian Eigenvector Landscapes (`poisson_2d_epsilon_breaking`)
**File:** `experiments/poisson_2d_epsilon_breaking.py`

Same unit-disk setup as `poisson_2d_rotation` but with a mixed source f_ε = 4ε + (1−ε)x. After finding the critical point θ_c, the full Hessian H_ε is computed and the gradient-norm landscape is visualised in the 2D plane spanned by:
- **v₁** = flatten(W₁)
- **v₂** = qₙ(H_ε) — the n-th eigenvector of H_ε (ascending eigenvalue order)

for **n = 1, 2, 3, 4** simultaneously, displayed as a single 2×2 figure. The orbit ring (dark circle) visible at ε=1 collapses as ε moves away from 1; the Hessian eigenvector directions reveal which parameter-space directions remain approximately flat.

**Output:** 1 figure (2×2 panel grid)

---

### 5. 2D Poisson Hessian Eigenvector Walk (`poisson_2d_hessian_walk`)
**File:** `experiments/poisson_2d_hessian_walk.py`

Starting from a critical point θ_c, the experiment walks repeatedly along the n-th Hessian eigenvector and tracks how much that eigenvector direction rotates as the walk moves through parameter space. At each step the Hessian is recomputed and the angle of the new eigenvector to the initial one is recorded.

**Output:** 1 figure (angle vs step curve)

---

### 6. Burgers: Symmetry of Critical Points and Symmetry Breaking (`burgers_symmetry`)
**File:** `experiments/burgers_symmetry.py`

**Part 1** — Verifies **Lemma 1** for the Burgers PINN. Trains a critical point θ_c via SGD + Newton, applies the parameter-space map Φ (negate x-column of W₁, negate W₂ and b₂), obtains a second critical point. Both are displayed alongside the exact solution.

**Part 2** — Tracks two branches of critical points as the IC offset ε varies from 0 to 0.3 (**Lemma 3**). Verifies the cross-relation: Φ(θ₊(ε)) is critical for L_{−ε}.

**Output:** 3 figures

---

### 7. Helmholtz 2D: Saddle Pair via Φ (`helmholtz_symmetry`)
**File:** `experiments/helmholtz_symmetry.py`

Solves the 2D Helmholtz equation u_xx + u_yy + k²u = f on [−1,1]² (exact solution u* = sin(πx)sin(πy)). Uses the symmetry Φ: (x,y) → (−x,−y) to construct a second critical point from the first. Displays both saddle solutions and the exact solution as density plots.

**Output:** 1 figure (3-panel)

---

### 8. Bifurcation Continuation (`bifurcation`)
**File:** `experiments/bifurcation.py`

Tracks two branches of critical points as a source perturbation ε varies from 0 to 2. Newton continuation follows each branch from a common symmetric critical point at ε=0. Demonstrates the **pitchfork bifurcation** (Section 4 of theory.md) numerically: the two branches separate then merge back toward a single function.

**Output:** 2 figures (branch solutions + distance to merging function)

---

### 9. Flat Directions and Symmetric Subspace Invariance (`flat_direction`)
**File:** `experiments/flat_direction.py`

**Part 1** — Demonstrates **Lemma 4** (zero-type neuron flat direction). Sets up a 3-neuron network with neurons 0 and 1 having identical incoming weights. Sweeps the parameter s that redistributes outgoing weight between them: loss is constant, gradient norm varies.

**Part 2** — Demonstrates that the symmetric subspace H_G is forward-invariant under gradient flow. Uses a Reynolds-operator architecture û(x) = ½[f(x)+f(1−x)] to enforce symmetry, then tracks the asymmetry metric ‖u(x)−u(1−x)‖² during gradient descent — it stays near zero.

**Output:** 2 figures

---

### 10. MEP Barriers (`mep_barriers`) [slow]
**File:** `experiments/mep_barriers.py`

Computes Minimum Energy Paths (NEB algorithm) in two settings:
- **Part 1 (flat direction):** MEP between two perturbed copies of the same critical point; the flat direction from zero-type neuron symmetry means the barrier is near-zero.
- **Part 2 (saddle-to-saddle):** MEP between two independently trained critical points; annotates barrier height and endpoint parameter labels θ₁, θ₂.

**Output:** 2 figures

---

### 11. Mode Connectivity vs Architecture Width (`mode_connectivity`) [slow]
**File:** `experiments/mode_connectivity.py`

Compares MEP barrier heights across network widths 1–5 hidden neurons on the 1D Poisson PINN. Wider networks have more symmetry-induced flat directions, potentially lowering the barrier. All MEP loss profiles shown on a single overlay.

**Output:** 1 figure

---

### 12. 3D Loss Landscape Visualisation (`loss_landscape_3d`)
**File:** `experiments/loss_landscape_3d.py`

Creates a 3D surface visualization of a separable 4th-order double-well loss function and traces the MEP along the level curve near the saddle point, illustrating the concept of minimum energy paths in the landscape.

**Output:** 1 figure (SVG)

---

## Dependencies

```bash
pip install torch numpy matplotlib scikit-learn scipy
```

Python 3.8+, PyTorch 2.0+ recommended.

---

## References

> *Loss Landscape Geometry Reveals Failure Modes of Physics-Informed Neural Networks.* (2024)

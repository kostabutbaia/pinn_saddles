"""
2D Square Poisson – W1 Rotation Plane with Epsilon Source.

Domain: Ω = [-1,1]², zero Dirichlet BC on all four edges.
PDE:    u_xx + u_yy + f_ε(x) = 0
        f_ε(x,y) = 4ε + (1-ε)x

The two exploration directions in parameter space are:
  v1 ∝ W1          (along the trained first-layer weight matrix)
  v2 ∝ W1 J        (W1 rotated 90°, J = [[0,1],[-1,0]])

These are the same directions used in poisson_2d_rotation (disk),
letting us compare how the orbit structure changes on a square domain
and under the epsilon symmetry-breaking source.

Scan: θ(s1,s2) = θ_c with W1 ← (s1/R)·W1_c + (s2/R)·(W1_c J),
all other parameters held at θ_c.

Output: density plot of log(1+|∇L_ε(θ)|) over the (v1, v2) plane
for two values of epsilon: 1.0 (symmetric constant source) and 0.5.
"""

import copy
import numpy as np
import torch
import matplotlib.pyplot as plt
import random

from core.MLP import Model
from core.train import train_nn_gd
from optimization.newton import train_nn_newton

torch.set_default_dtype(torch.float64)
seed = 13
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def _grad_norm(model, loss_fn):
    loss = loss_fn(model)
    gs = torch.autograd.grad(loss, model.parameters(),
                             retain_graph=False, create_graph=False)
    return torch.cat([g.reshape(-1) for g in gs]).norm().item()


def _make_data(N_INT=2000, N_BDY=300):
    """Interior and boundary points for [-1,1]²."""
    x_train = 2.0 * torch.rand(N_INT, 2) - 1.0
    x_train.requires_grad_(True)

    n = N_BDY // 4
    t = torch.linspace(-1.0, 1.0, n)
    x_bdy = torch.cat([
        torch.stack([torch.full_like(t, -1.0), t], dim=1),  # left
        torch.stack([torch.full_like(t,  1.0), t], dim=1),  # right
        torch.stack([t, torch.full_like(t, -1.0)], dim=1),  # bottom
        torch.stack([t, torch.full_like(t,  1.0)], dim=1),  # top
    ])
    return x_train, x_bdy


def _make_loss(x_train, x_bdy, eps):
    def loss_fn(model):
        u  = model(x_train)
        g  = torch.autograd.grad(u, x_train, torch.ones_like(u),
                                 create_graph=True)[0]
        gx = torch.autograd.grad(g[:, 0:1], x_train,
                                 torch.ones_like(g[:, 0:1]), create_graph=True)[0]
        gy = torch.autograd.grad(g[:, 1:2], x_train,
                                 torch.ones_like(g[:, 1:2]), create_graph=True)[0]
        source = 4.0 * eps + (1.0 - eps) * x_train[:, 0:1]
        pde    = torch.mean((gx[:, 0:1] + gy[:, 1:2] + source) ** 2)
        bdy    = torch.mean(model(x_bdy) ** 2)
        return pde + bdy
    return loss_fn


def _scan_landscape(model, loss_fn, GRID=100):
    """Scan log|∇L| over the (W1, W1·J) plane in parameter space."""
    W1_c   = model.net[0].weight.detach().clone()       # (2, 2)
    R      = W1_c.norm().item()
    J_perp = torch.tensor([[0., 1.], [-1., 0.]], dtype=torch.float64)
    W1_v2  = W1_c @ J_perp

    extent = 1.75 * R
    s_vals = np.linspace(-extent, extent, GRID)
    grad_map = np.zeros((GRID, GRID))

    probe = copy.deepcopy(model)
    for i, s1 in enumerate(s_vals):
        for j, s2 in enumerate(s_vals):
            W1_new = (s1 / R) * W1_c + (s2 / R) * W1_v2
            with torch.no_grad():
                probe.net[0].weight.copy_(W1_new)
            grad_map[j, i] = _grad_norm(probe, loss_fn)

    return grad_map, R, extent


def _run_one(eps, ax, title):
    x_train, x_bdy = _make_data()
    loss_fn = _make_loss(x_train, x_bdy, eps)

    model = Model([2], 'tanh', in_features=2)
    train_nn_gd(model, loss_fn, 3000, 1e-3)
    train_nn_newton(model, loss_fn, x_train, 600, 5e-2)
    gn = _grad_norm(model, loss_fn)
    print(f'  ε={eps}  |∇L| at θ_c = {gn:.2e}')

    grad_map, R, extent = _scan_landscape(model, loss_fn)

    log_map = np.log1p(grad_map)
    im = ax.imshow(
        log_map,
        extent=[-extent, extent, -extent, extent],
        origin='lower', cmap='viridis', aspect='equal',
    )
    # Dashed circle at radius R — the SO(2) orbit locus on the disk
    phi_ring = np.linspace(0, 2 * np.pi, 400)
    ax.plot(R * np.cos(phi_ring), R * np.sin(phi_ring),
            'w--', linewidth=1.5, alpha=0.75,
            label=rf'$r = \|W_1\|_F = {R:.2f}$')
    ax.set_xlabel(r'$s_1$  (along $v_1 = W_1$)', fontsize=10)
    ax.set_ylabel(r'$s_2$  (along $v_2 = W_1 J$)', fontsize=10)
    ax.set_title(title, fontsize=10)
    ax.legend(loc='upper right', fontsize=7)
    return im


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    print('Running ε=1.0 (constant source, square domain) …')
    im0 = _run_one(1.0, axes[0],
                   r'$\log(1+|\nabla L_\varepsilon|)$  —  $\varepsilon=1.0$  (symmetric source)')

    print('Running ε=0.5 (broken source, square domain) …')
    im1 = _run_one(0.01, axes[1],
                   r'$\log(1+|\nabla L_\varepsilon|)$  —  $\varepsilon=0.01$  (broken source)')

    for ax, im in zip(axes, [im0, im1]):
        plt.colorbar(im, ax=ax).set_label(r'$\log(1+|\nabla L|)$', fontsize=9)

    fig.suptitle(
        r'Square domain $[-1,1]^2$: $\nabla L$ landscape in $(v_1=W_1,\; v_2=W_1 J)$ plane',
        fontsize=11,
    )
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()

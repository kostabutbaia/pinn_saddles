"""
2D Unit-Disk Poisson – SO(2) Rotation Orbit: Ring of Saddles.

Extension of poisson_2d. The domain Ω = {x²+y²≤1} and the PDE
u_xx + u_yy + 4 = 0 with BC u=0 are both SO(2)-invariant. The
parameter-space map Φ_φ: W_1 → W_1 R_{-φ} maps any saddle θ_c onto
an entire circle of saddles.

For a saddle with first-layer weights W_1, the orbit lies in the
2D plane spanned by:
  v_1 ∝ flatten(W_1)          (radial — along W_1 from orbit centre)
  v_2 ∝ flatten(W_1 J)        (tangential — 90°-rotated W_1, J=[[0,1],[-1,0]])

Coordinates are centred at θ_centre = (W_1=0, b_1, W_2, b_2) so that
θ(s_1, s_2) = θ_centre + (s_1/R) v_1 + (s_2/R) v_2, with R = ||W_1||_F.
The orbit Φ_φ(θ_c) lives on the circle s_1²+s_2² = R².

Output: density plot of log(1+|∇L(θ)|) over the (v_1, v_2) plane;
the ring at radius R appears dark (|∇L| ≈ 0).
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


def _get_flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _set_flat_params(model, flat_vec):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat_vec[offset:offset + n].reshape(p.shape))
        offset += n


def _compute_hessian(model, loss_fn):
    """Full parameter-space Hessian at current model weights."""
    params = list(model.parameters())
    P = sum(p.numel() for p in params)
    loss = loss_fn(model)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    flat_grad = torch.cat([g.reshape(-1) for g in grads])
    H = torch.zeros(P, P, dtype=torch.float64)
    for i in range(P):
        row = torch.autograd.grad(flat_grad[i], params, retain_graph=True)
        H[i] = torch.cat([g.reshape(-1).detach() for g in row])
    return H


def main():
    # Training data — large N to minimise rotational-symmetry discretisation error
    N_INT, N_BDY = 2000, 300
    r_samp  = torch.sqrt(torch.rand(N_INT))
    phi_samp = 2 * np.pi * torch.rand(N_INT)
    x_train  = torch.stack([r_samp * torch.cos(phi_samp),
                             r_samp * torch.sin(phi_samp)], dim=1)
    x_train.requires_grad_(True)
    phi_b = torch.linspace(0, 2 * np.pi, N_BDY + 1)[:-1]
    x_bdy = torch.stack([torch.cos(phi_b), torch.sin(phi_b)], dim=1)

    def loss_fn(model):
        u  = model(x_train)
        g  = torch.autograd.grad(u, x_train, torch.ones_like(u),
                                  create_graph=True)[0]
        gx = torch.autograd.grad(g[:, 0:1], x_train,
                                  torch.ones_like(g[:, 0:1]), create_graph=True)[0]
        gy = torch.autograd.grad(g[:, 1:2], x_train,
                                  torch.ones_like(g[:, 1:2]), create_graph=True)[0]
        pde   = torch.mean((gx[:, 0:1] + gy[:, 1:2] + 4.0)**2)
        bdy   = torch.mean(model(x_bdy)**2)
        return pde + bdy

    # Find saddle θ_c
    model = Model([2], 'tanh', in_features=2)
    train_nn_gd(model, loss_fn, 3000, 1e-3)
    train_nn_newton(model, loss_fn, x_train, 600, 5e-2)
    gn = _grad_norm(model, loss_fn)
    print(f'Saddle |∇L| = {gn:.2e}')

    # Rotation orbit plane in parameter space
    # W_1 has shape (2, 2); J = [[0,1],[-1,0]] gives 90° rotation of input weights
    W1_c   = model.net[0].weight.detach().clone()           # (2, 2)
    R      = W1_c.norm().item()                             # orbit radius = ||W_1||_F
    J_perp = torch.tensor([[0., 1.], [-1., 0.]])
    W1_v2  = W1_c @ J_perp                                  # perpendicular direction

    # Verify a few orbit points have small |∇L|
    probe = copy.deepcopy(model)
    for phi_check in [np.pi / 4, np.pi / 2, np.pi]:
        R_neg = torch.tensor([[np.cos(phi_check),  np.sin(phi_check)],
                              [-np.sin(phi_check), np.cos(phi_check)]])
        with torch.no_grad():
            probe.net[0].weight.copy_(W1_c @ R_neg)
        gn_orb = _grad_norm(probe, loss_fn)
        print(f'  φ={np.degrees(phi_check):.0f}°  orbit |∇L| = {gn_orb:.2e}')

    # Gradient-norm landscape over (s_1, s_2) grid
    # θ(s1, s2) = θ_centre + (s1/R)*W1_c + (s2/R)*W1_v2  (only W_1 varies)
    GRID   = 100
    extent = 1.75 * R
    s_vals = np.linspace(-extent, extent, GRID)
    grad_map = np.zeros((GRID, GRID))

    with torch.no_grad():
        probe.net[0].weight.copy_(W1_c)      # restore to θ_c

    for i, s1 in enumerate(s_vals):
        for j, s2 in enumerate(s_vals):
            W1_new = (s1 / R) * W1_c + (s2 / R) * W1_v2
            with torch.no_grad():
                probe.net[0].weight.copy_(W1_new)
            grad_map[j, i] = _grad_norm(probe, loss_fn)

    # Plot
    fig, ax = plt.subplots(figsize=(6, 5))
    log_map = np.log1p(grad_map)
    im = ax.imshow(
        log_map,
        extent=[-extent, extent, -extent, extent],
        origin='lower', cmap='viridis', aspect='equal',
    )
    # Annotate the SO(2) orbit ring
    phi_ring = np.linspace(0, 2 * np.pi, 400)
    ax.plot(R * np.cos(phi_ring), R * np.sin(phi_ring),
            'w--', linewidth=1.5, alpha=0.75,
            label=rf'SO(2) orbit  $R = \|W_1\|_F = {R:.2f}$')
    # Mark θ_c (s1=R, s2=0)
    # ax.scatter([R], [0], color='red', s=50, zorder=6, label=r'$\theta_c$')
    ax.set_xlabel(r'$s_1$  (along $v_1 \propto W_1$)', fontsize=11)
    ax.set_ylabel(r'$s_2$  (along $v_2 \propto W_1 J$)', fontsize=11)
    ax.set_title(r'$\log(1 + |\nabla_\theta L|)$  over SO(2) rotation orbit plane',
                 fontsize=11)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(r'$\log(1 + |\nabla L|)$', fontsize=10)
    ax.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()

"""
2D Unit-Disk Poisson – Hessian Eigenvector Walk.

Starting from a critical point θ_c of the Poisson PINN loss, we
repeatedly step along the n-th eigenvector of the local Hessian and
track how much that eigenvector direction rotates as we move through
parameter space.

PDE: u_xx + u_yy + f_ε(x,y) = 0, f_ε = 4ε + (1-ε)x, on the unit disk.

Algorithm:
  1. Find θ_c via GD + Newton.
  2. Compute H(θ_c), extract eigenvector q_n (n-th ascending eigenvalue).
  3. Walk: θ ← θ + step × q_n; recompute H(θ); measure angle of new q_n
     to the initial q_n(θ_c).

Output: plot of angle (in degrees) vs walk step.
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


if __name__ == '__main__':
    N_INT, N_BDY = 2000, 300
    r_samp   = torch.sqrt(torch.rand(N_INT))
    phi_samp = 2 * np.pi * torch.rand(N_INT)
    x_train  = torch.stack([r_samp * torch.cos(phi_samp),
                             r_samp * torch.sin(phi_samp)], dim=1)
    x_train.requires_grad_(True)
    phi_b = torch.linspace(0, 2 * np.pi, N_BDY + 1)[:-1]
    x_bdy = torch.stack([torch.cos(phi_b), torch.sin(phi_b)], dim=1)
    eps = 0.5

    def loss_fn(model):
        u  = model(x_train)
        g  = torch.autograd.grad(u, x_train, torch.ones_like(u),
                                  create_graph=True)[0]
        gx = torch.autograd.grad(g[:, 0:1], x_train,
                                  torch.ones_like(g[:, 0:1]), create_graph=True)[0]
        gy = torch.autograd.grad(g[:, 1:2], x_train,
                                  torch.ones_like(g[:, 1:2]), create_graph=True)[0]
        source = 4.0 * eps + (1.0 - eps) * x_train[:, 0:1]
        pde    = torch.mean((gx[:, 0:1] + gy[:, 1:2] + source)**2)
        bdy    = torch.mean(model(x_bdy)**2)
        return pde + bdy

    model = Model([2], 'tanh', in_features=2)
    train_nn_gd(model, loss_fn, 3000, 1e-3)
    train_nn_newton(model, loss_fn, x_train, 600, 5e-2)
    gn = _grad_norm(model, loss_fn)
    print(f'Saddle |∇L| = {gn:.2e}')

    n_eig        = 4
    hessian_step = 0.05
    n_steps      = 40

    probe      = copy.deepcopy(model)
    theta_curr = _get_flat_params(probe)

    print('Computing initial Hessian …')
    H0 = _compute_hessian(probe, loss_fn)
    eigvals0, eigvecs0 = torch.linalg.eigh(H0)
    initial_direction = eigvecs0[:, n_eig].clone()
    current_direction = initial_direction.clone()
    print(f'  λ_{n_eig} = {eigvals0[n_eig].item():.4e}')

    angles = [0.0]
    for step in range(n_steps):
        theta_curr = theta_curr + hessian_step * current_direction
        with torch.no_grad():
            _set_flat_params(probe, theta_curr)

        H_new = _compute_hessian(probe, loss_fn)
        eigvals_new, eigvecs_new = torch.linalg.eigh(H_new)
        new_dir = eigvecs_new[:, n_eig]

        if torch.dot(new_dir, current_direction) < 0:
            new_dir = -new_dir
        current_direction = new_dir

        cos_a     = torch.clamp(torch.dot(current_direction, initial_direction), -1.0, 1.0)
        angle_deg = torch.acos(cos_a).item() * 180.0 / np.pi
        angles.append(angle_deg)
        print(f'  step {step + 1:3d}  angle = {angle_deg:.2f}°'
              f'  λ_{n_eig} = {eigvals_new[n_eig].item():.4e}')

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(n_steps + 1), angles, marker='o', markersize=4, linewidth=1.5)
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Step', fontsize=11)
    ax.set_ylabel(rf'Angle to initial $q_{{{n_eig}}}(\theta_c)$ (degrees)', fontsize=11)
    ax.set_title(
        rf'Hessian walk along $q_{{{n_eig}}}$: rotation of eigenvector'
        rf' ($\varepsilon={eps}$, step$={hessian_step}$)',
        fontsize=10)
    plt.tight_layout()
    plt.show()

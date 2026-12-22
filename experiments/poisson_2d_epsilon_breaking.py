"""
2D Unit-Disk Poisson – Epsilon Symmetry Breaking: Hessian Eigenvector Landscapes.

Same setup as poisson_2d_rotation but with a mixed source
  f_ε(x,y) = 4ε + (1-ε)x,
which breaks SO(2) symmetry for ε ≠ 1.

After finding the critical point θ_c we compute the full Hessian H_ε
and plot the gradient-norm landscape in the 2D plane spanned by

  v₁ = flatten(W₁)   (along first-layer weight matrix)
  v₂ = qₙ(H_ε)       (n-th eigenvector of H_ε, ascending eigenvalue order)

for n = 1, 2, 3, 4 — displayed as a single 2×2 figure.

The orbit ring (dark circle) visible at ε=1 collapses to isolated saddles
as ε moves away from 1; the Hessian eigenvector directions reveal which
parameter-space directions remain approximately flat.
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
    eps = 1.0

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

    W1_c = model.net[0].weight.detach().clone()
    R    = W1_c.norm().item()
    P    = sum(p.numel() for p in model.parameters())
    v1   = torch.zeros(P, dtype=torch.float64)
    v1[:W1_c.numel()] = W1_c.reshape(-1)

    print('Computing Hessian …')
    H = _compute_hessian(model, loss_fn)
    eigvals, eigvecs = torch.linalg.eigh(H)

    theta_c = _get_flat_params(model)
    GRID    = 100
    extent  = 1.75 * R
    s_vals  = np.linspace(-extent, extent, GRID)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for idx, n in enumerate([1, 2, 3, 4]):
        ax        = axes[idx // 2][idx % 2]
        lambda_n  = eigvals[n].item()
        v2        = eigvecs[:, n]

        print(f'  n={n}  λ_{n} = {lambda_n:.4e}  — scanning landscape …')
        grad_map = np.zeros((GRID, GRID))
        probe = copy.deepcopy(model)
        for i, s1 in enumerate(s_vals):
            for j, s2 in enumerate(s_vals):
                theta_new = theta_c + (s1 / R) * v1 + s2 * v2
                with torch.no_grad():
                    _set_flat_params(probe, theta_new)
                grad_map[j, i] = _grad_norm(probe, loss_fn)

        log_map = np.log1p(grad_map)
        im = ax.imshow(
            log_map,
            extent=[-extent, extent, -extent, extent],
            origin='lower', cmap='viridis', aspect='equal',
        )
        ax.scatter([0], [0], color='red', s=50, zorder=6,
                   label=r'$\theta_c$  ($s_1=s_2=0$)')
        ax.set_xlabel(r'$s_1$  (along $v_1 = \mathrm{flatten}(W_1)$)', fontsize=10)
        ax.set_ylabel(
            rf'$s_2$  ($q_{{{n}}}(H_\varepsilon)$,  $\lambda_{{{n}}}={lambda_n:.2e}$)',
            fontsize=9)
        ax.set_title(rf'$n={n}$  eigenvalue $\lambda_{{{n}}}={lambda_n:.2e}$', fontsize=10)
        ax.legend(loc='upper right', fontsize=7)
        plt.colorbar(im, ax=ax).set_label(r'$\log(1+|\nabla L|)$', fontsize=9)

    fig.suptitle(
        rf'$\log(1+|\nabla_\theta L_\varepsilon|)$ — Hessian eigenvector directions'
        rf' $n=1,2,3,4$  ($\varepsilon={eps}$)',
        fontsize=12,
    )
    plt.tight_layout()
    plt.show()

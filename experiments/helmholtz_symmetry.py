"""
Helmholtz 2D – Saddle-Point Pair from Symmetry.

PDE:  u_xx + u_yy + k^2 u = f(x,y),  (x,y) in [-1,1]^2
BC :  u = u*(x,y)  on boundary
Exact:  u*(x,y) = sin(pi x) sin(pi y),  k=1

The map  Phi: (x,y) -> (-x,-y)  is an isometry satisfying
u_{Phi(theta)}(x,y) = u_theta(-x,-y).  Applying Phi to a converged
critical point yields a second independent saddle point.
"""

import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
import copy
import random

from core.MLP import Model
from core.train import train_nn
from optimization.newton import train_nn_newton

seed = 13
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def apply_phi(model):
    """Phi: u_{Phi(theta)}(x,y) = u_theta(-x,-y)."""
    pm = copy.deepcopy(model)
    linears = [m for m in pm.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        linears[0].weight[:, 0].neg_()
        linears[0].weight[:, 1].neg_()
    return pm


def get_grad_norm(loss_fn, model):
    loss = loss_fn(model)
    grads = torch.autograd.grad(loss, model.parameters(),
                                retain_graph=False, create_graph=False)
    return torch.cat([g.reshape(-1) for g in grads]).norm().item()


def main():
    n_plot = 100
    x_p = torch.linspace(-1, 1, n_plot)
    y_p = torch.linspace(-1, 1, n_plot)
    Xp, Yp = torch.meshgrid(x_p, y_p, indexing='ij')
    plot_input = torch.stack([Xp.reshape(-1), Yp.reshape(-1)], dim=1)

    N_SIDE = int(np.sqrt(600))
    x = torch.linspace(-1, 1, N_SIDE)
    y = torch.linspace(-1, 1, N_SIDE)
    Xg, Yg = torch.meshgrid(x, y, indexing='ij')
    x_train = torch.stack([Xg.reshape(-1), Yg.reshape(-1)], dim=1)
    x_train.requires_grad_(True)

    t = torch.linspace(-1, 1, 50)
    ones = torch.ones_like(t)
    x_boundary = torch.cat([
        torch.stack([t, -ones], dim=1), torch.stack([t,  ones], dim=1),
        torch.stack([-ones, t], dim=1), torch.stack([ ones, t], dim=1),
    ], dim=0)

    a1, a2, k, pi = 1.0, 1.0, 1.0, np.pi

    def exact_sol(pts):
        return torch.sin(a1 * pi * pts[:, 0:1]) * torch.sin(a2 * pi * pts[:, 1:2])

    def force_term(pts):
        return (k**2 - (a1**2 + a2**2) * pi**2) * exact_sol(pts)

    def loss_fn_pinn(model):
        u = model(x_train)
        g  = torch.autograd.grad(u, x_train, torch.ones_like(u), create_graph=True)[0]
        u_x = g[:, 0:1]; u_y = g[:, 1:2]
        gx = torch.autograd.grad(u_x, x_train, torch.ones_like(u_x), create_graph=True)[0]
        gy = torch.autograd.grad(u_y, x_train, torch.ones_like(u_y), create_graph=True)[0]
        u_xx = gx[:, 0:1]; u_yy = gy[:, 1:2]
        pde_loss   = torch.mean((u_xx + u_yy + k**2 * u - force_term(x_train))**2)
        bound_loss = torch.mean((model(x_boundary) - exact_sol(x_boundary))**2)
        return pde_loss + bound_loss

    model = Model([5], 'tanh', in_features=2)
    train_nn('adam', model, loss_fn_pinn, 1500, 1e-3)
    train_nn_newton(model, loss_fn_pinn, x_train, 600, 5e-2)

    model2 = apply_phi(model)

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    with torch.no_grad():
        U  = model(plot_input).reshape(n_plot, n_plot)
        U2 = model2(plot_input).reshape(n_plot, n_plot)
        U_exact = exact_sol(plot_input).reshape(n_plot, n_plot)

    for ax, U_data, title in zip(axes,
            [U, U2, U_exact],
            [f"Saddle Point 1\n|∇L|={get_grad_norm(loss_fn_pinn, model):.2e}",
             f"Saddle Point 2\n|∇L|={get_grad_norm(loss_fn_pinn, model2):.2e}",
             r"Exact $u=\sin(\pi x)\sin(\pi y)$"]):
        ax.imshow(U_data.numpy(), extent=[-1, 1, -1, 1], origin='lower', cmap='viridis')
        ax.set_title(title); ax.set_xlabel("x"); ax.set_ylabel("y")

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()

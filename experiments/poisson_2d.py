"""
2D Unit-Disk Poisson – Saddle Points.

PDE:  u_xx + u_yy + 4 = 0,  x^2 + y^2 < 1
BC :  u = 0 on the unit circle

Exact solution: u*(x,y) = 1 - x^2 - y^2

Finds two independent saddle points from different random seeds via
GD + Newton, then displays them alongside the exact solution.
"""

import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
import random

from core.MLP import Model
from core.train import train_nn_gd
from optimization.newton import train_nn_newton

seed = 13
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def get_grad_norm(loss_fn, model):
    loss = loss_fn(model)
    grads = torch.autograd.grad(loss, model.parameters(),
                                retain_graph=False, create_graph=False)
    return torch.cat([g.reshape(-1) for g in grads]).norm().item()


def main():
    n_plot = 100
    x_p = torch.linspace(-1, 1, n_plot)
    y_p = torch.linspace(-1, 1, n_plot)
    X, Y = torch.meshgrid(x_p, y_p, indexing='ij')
    mask = X**2 + Y**2 <= 1
    plot_input = torch.stack([X[mask], Y[mask]], dim=1)

    N_INTERIOR, N_BOUNDARY = 1000, 200
    r     = torch.sqrt(torch.rand(N_INTERIOR))
    theta = 2 * np.pi * torch.rand(N_INTERIOR)
    x_train = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)
    x_train.requires_grad_(True)

    theta_b  = torch.linspace(0, 2 * np.pi, N_BOUNDARY + 1)[:-1]
    x_boundary = torch.stack([torch.cos(theta_b), torch.sin(theta_b)], dim=1)

    def loss_fn_pinn(model):
        u = model(x_train)
        g  = torch.autograd.grad(u, x_train, torch.ones_like(u), create_graph=True)[0]
        gx = torch.autograd.grad(g[:, 0:1], x_train, torch.ones_like(g[:, 0:1]), create_graph=True)[0]
        gy = torch.autograd.grad(g[:, 1:2], x_train, torch.ones_like(g[:, 1:2]), create_graph=True)[0]
        pde_loss   = torch.mean((gx[:, 0:1] + gy[:, 1:2] + 4.0)**2)
        bound_loss = torch.mean(model(x_boundary)**2)
        return pde_loss + bound_loss

    model  = Model([2], 'tanh', in_features=2)
    model2 = Model([2], 'tanh', in_features=2)
    random.seed(12); np.random.seed(12); torch.manual_seed(12)
    model2 = Model([2], 'tanh', in_features=2)

    for m in (model, model2):
        train_nn_gd(m, loss_fn_pinn, 3000, 1e-3)
        train_nn_newton(m, loss_fn_pinn, x_train, 600, 5e-2)

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    U  = torch.full_like(X, float('nan'))
    U2 = torch.full_like(X, float('nan'))
    with torch.no_grad():
        U[mask]  = model(plot_input).squeeze()
        U2[mask] = model2(plot_input).squeeze()

    U_exact = torch.full_like(X, float('nan'))
    U_exact[mask] = 1 - X[mask]**2 - Y[mask]**2

    for ax, U_data, title in zip(axes,
            [U, U2, U_exact],
            [f"Saddle Point 1\n|∇L| = {get_grad_norm(loss_fn_pinn, model):.2e}",
             f"Saddle Point 2\n|∇L| = {get_grad_norm(loss_fn_pinn, model2):.2e}",
             r"Exact $u(x,y)=1-x^2-y^2$"]):
        im = ax.imshow(U_data.numpy(), extent=[-1, 1, -1, 1],
                       origin='lower', cmap='viridis')
        ax.set_title(title); ax.set_xlabel("x"); ax.set_ylabel("y")

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()

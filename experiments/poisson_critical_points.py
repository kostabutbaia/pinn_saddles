"""
Poisson PINN – Critical Points and Functional PCA.

PDE:  u_xx + pi^2 sin(pi x) = 0,  x in (0,1)
BC :  u(0) = 1,  u(1) = 0  (asymmetric)

Finds 15 critical points via GD pretraining + Newton, then:
  1. Newton convergence curves (coloured by GD pretraining length)
  2. All critical point functions vs. true solution
  3. 10 fresh GD trajectories projected into 2D functional PCA space,
     with critical points shown as attractors
"""

import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import copy
import random

from core.MLP import Model
from core.train import train_nn_gd, train_nn_gd_md
from core.pca import functional_pca
from optimization.newton import train_nn_newton

seed = 13
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

PALETTE = {
    "true":     "#c0392b",
    "neutral":  "#2c3e50",
    "gd":       "#2980b9",
    "critical": "#e67e22",
    "start":    "#27ae60",
}


def main():
    OMEGA = np.pi
    x_train = torch.linspace(0, 1, 100).view(-1, 1)
    x_train.requires_grad = True

    def loss_fn_pinn(model):
        u_pred = model(x_train)
        u_x  = torch.autograd.grad(u_pred,  x_train, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x,     x_train, grad_outputs=torch.ones_like(u_x),   create_graph=True)[0]
        pde_loss   = torch.mean((u_xx + OMEGA**2 * torch.sin(OMEGA * x_train))**2)
        bound_loss = torch.mean(
            (model(torch.tensor([[0.0]])) - 1)**2 +
             model(torch.tensor([[1.0]]))**2
        )
        return pde_loss + bound_loss

    FIG_SIZE = (5.5, 4.5)

    # ── Plot 1: Newton convergence ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    cmap = plt.cm.viridis
    models = []
    for i in range(15):
        model = Model([3], 'tanh')
        train_nn_gd(model, loss_fn_pinn, i * 100, 1e-3)
        losses, _ = train_nn_newton(model, loss_fn_pinn, x_train, 1000, 5e-2)
        models.append(copy.deepcopy(model))
        ax.semilogy(losses, color=cmap(i / 14), lw=0.9, alpha=0.85)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1400))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("GD pre-training steps", fontsize=9)
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel(r"Loss $\mathcal{L}(\theta)$")
    ax.grid(True, which="major", ls="--", lw=0.4, alpha=0.5)
    plt.tight_layout()
    plt.show()

    # ── Plot 2: critical point solutions ─────────────────────────────────────
    x_plot = torch.linspace(0, 1, 200).view(-1, 1)
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for i, md in enumerate(models):
        ax.plot(x_plot.detach().numpy(), md(x_plot).detach().numpy(),
                color=PALETTE["neutral"], lw=0.75, alpha=0.55,
                label="Critical point" if i == 0 else None)
    ax.plot(x_plot.detach().numpy(),
            np.sin(OMEGA * x_plot.detach().numpy()) + 1 - x_plot.detach().numpy(),
            color=PALETTE["true"], lw=1.8, ls="--", label="True solution", zorder=5)
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$u(x)$")
    ax.legend(loc="upper right")
    ax.grid(True, which="major", ls="--", lw=0.4, alpha=0.5)
    plt.tight_layout()
    plt.show()

    # ── Plot 3: GD trajectories in functional PCA space ──────────────────────
    F = np.vstack([md(x_train).squeeze().detach().numpy() for md in models])
    scores, pca = functional_pca(F)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for i in range(10):
        model = Model([3], 'tanh')
        gd_models, _ = train_nn_gd_md(model, loss_fn_pinn, 10000, 1e-3)
        path_x = [pca.transform(gm(x_train).detach().numpy().flatten().reshape(1, -1))[0, 0] for gm in gd_models]
        path_y = [pca.transform(gm(x_train).detach().numpy().flatten().reshape(1, -1))[0, 1] for gm in gd_models]
        ax.plot(path_x, path_y, color=PALETTE["gd"], lw=0.7, alpha=0.55,
                label="GD trajectory" if i == 0 else None)
        ax.scatter(path_x[0], path_y[0], color=PALETTE["start"], s=18, zorder=6,
                   label="GD start" if i == 0 else None)
        step = 10
        for j in range(0, min(100, len(path_x) - 1), step):
            ax.annotate("", xy=(path_x[j+1], path_y[j+1]), xytext=(path_x[j], path_y[j]),
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=0.0,
                                        color=PALETTE["gd"], alpha=0.6))

    ax.scatter(scores[:, 0], scores[:, 1], color=PALETTE["critical"], s=40, zorder=7,
               edgecolors="white", linewidths=0.5, label="Critical point")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda k: labels[k])
    ax.legend([handles[o] for o in order], [labels[o] for o in order])
    ax.grid(True, which="major", ls="--", lw=0.4, alpha=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()

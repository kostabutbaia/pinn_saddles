"""
Minimum Energy Path (MEP) Barriers — Nudged Elastic Band.

Part 1 – Flat-direction barrier:
  Connects two perturbed copies of the same critical point.  Since they
  lie on the same zero-type-neuron flat direction, the MEP should show
  a near-zero energy barrier, confirming level-set connectivity.

Part 2 – Saddle-to-saddle barrier:
  Connects two independently trained critical points.  Uses 95 NEB
  pivots and annotates the barrier height and endpoint parameter values.
"""

import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
import copy
import random

from core.MLP import Model
from core.train import train_nn
from mep.mep import get_path
from optimization.newton import train_nn_newton

torch.set_default_dtype(torch.float64)
seed = 12
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def perturb(model, magnitude, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * magnitude)
    return model


def main():
    OMEGA = np.pi
    x_train = torch.linspace(0, 1, 100).view(-1, 1)
    x_train.requires_grad = True

    def loss_fn_pinn(model):
        u_pred = model(x_train)
        u_x  = torch.autograd.grad(u_pred,  x_train, torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x,     x_train, torch.ones_like(u_x),   create_graph=True)[0]
        pde_loss   = torch.mean((u_xx + OMEGA**2 * torch.sin(OMEGA * x_train))**2)
        bound_loss = torch.mean(
            (model(torch.tensor([[0.0]])) - 0.75)**2 +
            (model(torch.tensor([[1.0]])) - 0.75)**2
        )
        return pde_loss + bound_loss

    # ── Part 1: flat-direction barrier ───────────────────────────────────────
    print("Part 1: MEP along flat direction...")
    m_base = Model([3], 'tanh')
    train_nn('adam', m_base, loss_fn_pinn, 800, 1e-3)
    train_nn_newton(m_base, loss_fn_pinn, x_train, 500, 5e-2)

    m1_flat = copy.deepcopy(m_base)
    m2_flat = copy.deepcopy(m_base)
    perturb(m1_flat, magnitude=0.6, seed=4)
    perturb(m2_flat, magnitude=0.6, seed=5)

    models_flat = get_path(m1_flat, m2_flat, 95, loss_fn_pinn, 1,
                           [[300, 1e-3]], True, 'NEB (flat direction)')
    losses_flat = [loss_fn_pinn(m).item() for m in models_flat]

    plt.plot(losses_flat, 'b', label='MEP – flat direction')
    L_ref = 7.3919
    plt.axhline(y=L_ref, color='k', linestyle='--')
    plt.text(len(losses_flat) - 1, L_ref, r'$L=7.3919$', ha='right', va='bottom')
    plt.plot(0, losses_flat[0], 'ro')
    plt.text(0, losses_flat[0], r'$\theta_1$', ha='right', va='bottom', color='red')
    plt.plot(len(losses_flat) - 1, losses_flat[-1], 'ro')
    plt.text(len(losses_flat) - 1, losses_flat[-1], r'$\theta_2$', ha='left', va='bottom', color='red')
    plt.grid(); plt.legend()
    plt.xlabel('Model index'); plt.ylabel('Loss')
    plt.title('Part 1: MEP along flat direction')
    plt.show()

    # ── Part 2: saddle-to-saddle barrier ─────────────────────────────────────
    print("Part 2: MEP between independent saddle points...")
    m1_sad = Model([3], 'tanh')
    m2_sad = Model([3], 'tanh')
    train_nn('sgd',  m1_sad, loss_fn_pinn, 400, 1e-3)
    train_nn('adam', m2_sad, loss_fn_pinn, 2000, 1e-3)
    train_nn_newton(m2_sad, loss_fn_pinn, x_train, 500, 5e-2)

    models_sad = get_path(m1_sad, m2_sad, 95, loss_fn_pinn, 1,
                          [[300, 1e-3]], True, 'NEB (saddle-to-saddle)')
    losses_sad = [loss_fn_pinn(m).item() for m in models_sad]

    plt.plot(losses_sad, 'b', label='MEP – saddle to saddle')
    plt.axhline(y=L_ref, color='k', linestyle='--')
    plt.text(len(losses_sad) - 1, L_ref, r'$L=7.3919$', ha='right', va='bottom')
    plt.plot(0, losses_sad[0], 'ro')
    plt.text(0, losses_sad[0], r'$\theta_1$', ha='right', va='bottom', color='red')
    plt.plot(len(losses_sad) - 1, losses_sad[-1], 'ro')
    plt.text(len(losses_sad) - 1, losses_sad[-1], r'$\theta_2$', ha='left', va='bottom', color='red')
    plt.grid(); plt.legend()
    plt.xlabel('Model index'); plt.ylabel('Loss')
    plt.title('Part 2: MEP between saddle points')
    plt.show()


if __name__ == '__main__':
    main()

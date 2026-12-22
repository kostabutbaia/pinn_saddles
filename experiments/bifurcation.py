"""
Bifurcation Continuation – Pitchfork at a Symmetric Source.

PDE:  u_xx + pi^2 sin(pi x) + eps*(cos(pi x) + pi^2 sin(pi x)) = 0,  x in (0,1)
BC :  u(0) = u(1) = 0

At eps=0 the problem is symmetric (T(x)=1-x), giving a degenerate saddle.
Newton continuation tracks two branches as eps increases from 0 to 2,
demonstrating the pitchfork bifurcation described in Section 6 of theory.md.
"""

import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
import copy
import random

from core.MLP import Model
from core.train import train_nn_gd
from optimization.newton import train_nn_newton

seed = 16
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def main():
    OMEGA = np.pi
    x_train = torch.linspace(0, 1, 100).view(-1, 1)
    x_train.requires_grad = True

    def loss_fn_pinn(model, epsilon=0):
        u_pred = model(x_train)
        u_x  = torch.autograd.grad(u_pred,  x_train, torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x,     x_train, torch.ones_like(u_x),   create_graph=True)[0]
        source = OMEGA**2 * torch.sin(OMEGA * x_train) - epsilon * (
            torch.cos(OMEGA * x_train) + OMEGA**2 * torch.sin(OMEGA * x_train)
        )
        pde_loss   = torch.mean((u_xx + source)**2)
        bound_loss = torch.mean(model(torch.tensor([[0.0]]))**2 +
                                model(torch.tensor([[1.0]]))**2)
        return pde_loss + bound_loss

    loss_fn0 = lambda x: loss_fn_pinn(x, epsilon=0)

    model0     = Model([3], 'tanh')
    model0_sym = Model([3], 'tanh')
    for m in (model0, model0_sym):
        train_nn_gd(m, loss_fn0, 200, 1e-3)
        train_nn_newton(m, loss_fn0, x_train, 500, 5e-2)

    zero_crit = Model([3], 'tanh')
    train_nn_newton(zero_crit, loss_fn0, x_train, 500, 5e-2)

    epsilon = np.linspace(0, 2, 25)
    models      = [model0]
    models_sym  = [model0_sym]

    for eps in epsilon[1:]:
        fn = lambda x, e=eps: loss_fn_pinn(x, epsilon=e)
        m_e = copy.deepcopy(models[-1])
        train_nn_newton(m_e, fn, x_train, 500, 5e-2)
        models.append(m_e)

    for eps in epsilon[1:]:
        fn = lambda x, e=eps: loss_fn_pinn(x, epsilon=e)
        m_e = copy.deepcopy(models_sym[-1])
        train_nn_newton(m_e, fn, x_train, 500, 5e-2)
        models_sym.append(m_e)

    for i, m in enumerate(models):
        plt.plot(x_train.detach().numpy(), m(x_train).detach().numpy(),
                 'b', label='branch 1' if i == 0 else None)
    for i, m in enumerate(models_sym):
        plt.plot(x_train.detach().numpy(), m(x_train).detach().numpy(),
                 'g', label='branch 2' if i == 0 else None)
    plt.xlabel('x'); plt.ylabel(r'$\hat u_\theta(x)$')
    plt.title(r'Critical point functions along $\varepsilon\in[0,2]$')
    plt.legend(); plt.grid()
    plt.show()

    c1 = [torch.mean((m(x_train) - zero_crit(x_train))**2).detach().numpy() for m in models]
    c2 = [torch.mean((m(x_train) - zero_crit(x_train))**2).detach().numpy() for m in models_sym]

    plt.plot(epsilon, c1, label='branch 1')
    plt.plot(epsilon, c2, label='branch 2')
    plt.xlabel(r'$\varepsilon$')
    plt.ylabel('MSE to merging function')
    plt.title('Distance to merging function')
    plt.legend(); plt.grid()
    plt.show()


if __name__ == '__main__':
    main()

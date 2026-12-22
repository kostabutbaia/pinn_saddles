"""
Mode Connectivity vs Architecture Width.

Computes the Minimum Energy Path (MEP) between two independently trained
critical points across network widths 1–5.  Wider networks have more
symmetry-induced flat directions, potentially lowering the energy barrier.
All MEP loss profiles are shown on a single overlay plot.
"""

import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
import random

from core.MLP import Model
from core.train import train_nn
from mep.mep import get_path

seed = 15
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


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
            model(torch.tensor([[0.0]]))**2 +
            model(torch.tensor([[1.0]]))**2
        )
        return pde_loss + bound_loss

    for N in range(1, 6):
        model1 = Model([N], 'tanh')
        model2 = Model([N], 'tanh')
        train_nn('adam', model1, loss_fn_pinn, 5000, 1e-3)
        train_nn('adam', model2, loss_fn_pinn, 5000, 1e-3)

        models = get_path(model1, model2, 95, loss_fn_pinn, 10,
                          [[600, 1e-3]], False, 'NEB Algorithm')
        path_losses = [loss_fn_pinn(m).item() for m in models]
        print(f'width={N} done')
        plt.plot(path_losses, label=f'width={N}')

    plt.grid(); plt.legend()
    plt.xlabel('Step'); plt.ylabel('Loss')
    plt.title('Minimum Energy Paths vs Architecture Width')
    plt.show()


if __name__ == '__main__':
    main()

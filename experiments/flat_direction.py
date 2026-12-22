"""
Flat Directions and Symmetric Subspace Invariance.

Part 1 – Gradient along a zero-type neuron flat direction (Lemma 4):
  Set up a 3-neuron network where neurons 0 and 1 have identical incoming
  weights.  Sweep the parameter s that redistributes the outgoing weight
  between them (keeping total constant).  Shows:
    - Loss is exactly constant along this direction (network output unchanged)
    - Gradient norm varies and reaches a minimum at s=0.5

Part 2 – Symmetric subspace H_G is forward-invariant under gradient flow:
  Uses a Reynolds-operator architecture  u(x) = 0.5*(f(x)+f(1-x))  to
  force membership in H_G.  After pretraining to satisfy the symmetry
  constraint, runs pure gradient descent on the PINN loss and tracks the
  asymmetry metric ||u(x)-u(1-x)||^2 over time — it stays near zero.
"""

import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
import random

from core.MLP import Model
from core.train import train_nn_gd

seed = 13
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class SymmetricModel(nn.Module):
    """Reynolds-operator wrapper: u(x) = 0.5*(f(x) + f(1-x))."""
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x):
        return 0.5 * (self.base(x) + self.base(1.0 - x))


def main():
    OMEGA = np.pi

    # ── Part 1: flat direction ────────────────────────────────────────────────
    x_train_1d = torch.linspace(0, 1, 100).view(-1, 1)
    x_train_1d.requires_grad = True

    def loss_fn_pinn_1(model):
        u_pred = model(x_train_1d)
        u_x  = torch.autograd.grad(u_pred,  x_train_1d, torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x,     x_train_1d, torch.ones_like(u_x),   create_graph=True)[0]
        pde_loss   = torch.mean((u_xx + OMEGA**2 * torch.sin(OMEGA * x_train_1d))**2)
        bound_loss = torch.mean(
            (model(torch.tensor([[0.0]])) - 0.75)**2 +
            (model(torch.tensor([[1.0]])) - 0.75)**2
        )
        return pde_loss + bound_loss

    def get_grad_norm(loss_fn, model):
        loss = loss_fn(model)
        grads = torch.autograd.grad(loss, model.parameters(),
                                    retain_graph=False, create_graph=False)
        return torch.cat([g.reshape(-1) for g in grads]).norm()

    model = Model([3], 'tanh')
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    hidden_layer, output_layer = linears[0], linears[-1]

    with torch.no_grad():
        w_star, b_star = 0.8, 0.3
        hidden_layer.weight[0, 0] = w_star;  hidden_layer.bias[0] = b_star
        hidden_layer.weight[1, 0] = w_star;  hidden_layer.bias[1] = b_star
        hidden_layer.weight[2, 0] = -1.2;    hidden_layer.bias[2] = 0.5
        a_total = 0.9
        output_layer.weight[0, 2] = -0.4
        output_layer.bias[0]      = 0.0

    s_values   = np.linspace(-2, 3, 200)
    grad_norms = []
    loss_values = []
    for s in s_values:
        with torch.no_grad():
            output_layer.weight[0, 0] = s * a_total
            output_layer.weight[0, 1] = (1 - s) * a_total
        grad_norms.append(get_grad_norm(loss_fn_pinn_1, model).item())
        loss_values.append(loss_fn_pinn_1(model).item())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(s_values, grad_norms)
    axes[0].axvline(0.5, color='gray', linestyle='--', label='s=0.5 (symmetric point)')
    axes[0].set_xlabel('s'); axes[0].set_ylabel(r'$\|\nabla L\|$')
    axes[0].set_title('Gradient norm along flat direction (Part 1)'); axes[0].legend()
    axes[1].plot(s_values, loss_values)
    axes[1].axvline(0.5, color='gray', linestyle='--')
    axes[1].set_xlabel('s'); axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss along flat direction (should be constant)')
    plt.tight_layout()
    plt.savefig('flat_direction.png')
    plt.show()

    # ── Part 2: symmetric subspace invariance ─────────────────────────────────
    torch.manual_seed(14)
    x_half  = torch.linspace(0, 0.5, 500).view(-1, 1)
    x_sym   = torch.cat([x_half, 1.0 - torch.flip(x_half, [0])], dim=0)
    x_train_sym = torch.unique(x_sym).view(-1, 1)
    x_train_sym.requires_grad = True

    def loss_symmetry(model):
        return torch.mean((model(x_train_sym) - model(1.0 - x_train_sym))**2)

    def loss_fn_pinn_2(model):
        u_pred = model(x_train_sym)
        u_x  = torch.autograd.grad(u_pred,  x_train_sym, torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x,     x_train_sym, torch.ones_like(u_x),   create_graph=True)[0]
        pde_loss   = torch.mean((u_xx + OMEGA**2 * torch.sin(OMEGA * x_train_sym))**2)
        bound_loss = torch.mean(model(torch.tensor([[0.0], [1.0]]))**2)
        return pde_loss + bound_loss

    base_mlp = Model([15], 'tanh')
    sym_model = SymmetricModel(base_mlp)

    print("Phase 1: pre-training into H_G...")
    for _ in range(15000):
        sym_model.zero_grad()
        loss_symmetry(sym_model).backward()
        with torch.no_grad():
            for p in sym_model.parameters():
                p -= 1e-3 * p.grad

    symm_losses = []
    print("Phase 2: gradient descent on PINN loss...")
    for step in range(5000):
        if step % 25 == 0:
            symm_losses.append(loss_symmetry(sym_model).item())
        loss = loss_fn_pinn_2(sym_model)
        sym_model.zero_grad()
        loss.backward()
        with torch.no_grad():
            for p in sym_model.parameters():
                p -= 1e-4 * p.grad

    plt.figure(figsize=(6, 4))
    plt.plot(symm_losses, color='purple', linewidth=2)
    plt.yscale('log')
    plt.title(r"Asymmetry metric $\|u(x)-u(1-x)\|^2$ stays near zero (Part 2)")
    plt.xlabel("Gradient descent steps (×25)")
    plt.ylabel("Asymmetry")
    plt.grid(True, which="both", ls="--")
    plt.tight_layout()
    plt.show()

    print(f"Final asymmetry: {symm_losses[-1]:.2e}")


if __name__ == '__main__':
    main()

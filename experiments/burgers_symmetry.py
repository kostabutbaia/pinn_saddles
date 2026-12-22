"""
Burgers PINN – Symmetry of Critical Points.

PDE:  u_t + u u_x = nu u_xx,  x in [-1,1], t in [0,1]
IC :  u(x,0) = sin(pi x)  (+ optional offset eps)
BC :  u(±1,t) = 0

The Z2 symmetry  Phi: (x,t) -> (-x,t)  induces the parameter-space map
  Phi(theta): negate x-column of W1, negate W2 and b2.
This satisfies  u_{Phi(theta)}(x,t) = -u_theta(-x,t).

Part 1 – Symmetry of critical points (Lemma 1):
  Train one critical point theta_c, apply Phi to obtain a second.
  Verify both have small gradient norms.

Part 2 – Symmetry breaking under IC offset (Lemma 3):
  When the IC becomes u(x,0) = sin(pi x) + eps (non-odd), the symmetry
  breaks. Track two critical-point branches via Newton continuation and
  verify  Phi(theta_+(eps)) is critical for L_{-eps}.
"""

import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
import copy
import random

from core.MLP import Model
from core.train import train_nn
from core.burgers_exact import burgers_exact
from optimization.newton import train_nn_newton

seed = 3
torch.set_default_dtype(torch.float64)
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

NU = 0.1

Nx, Nt = 30, 30
xx = torch.linspace(-1.0, 1.0, Nx)
tt = torch.linspace(0.05, 1.0, Nt)
X, T = torch.meshgrid(xx, tt, indexing='ij')
xt_int_base = torch.stack([X.flatten(), T.flatten()], dim=1)

x_ic  = torch.linspace(-1.0, 1.0, 15)
xt_ic_base = torch.stack([x_ic, torch.zeros_like(x_ic)], dim=1)

t_bc  = torch.linspace(0.0, 1.0, 10)
xt_bc = torch.cat([
    torch.stack([-torch.ones_like(t_bc), t_bc], dim=1),
    torch.stack([ torch.ones_like(t_bc), t_bc], dim=1),
])


def apply_phi(model):
    """Phi: u_{Phi(theta)}(x,t) = -u_theta(-x,t)."""
    pm = copy.deepcopy(model)
    linears = [m for m in pm.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        linears[0].weight[:, 0].neg_()
        linears[-1].weight.neg_()
        linears[-1].bias.neg_()
    return pm


def main():
    # ── Part 1: symmetry of critical points ──────────────────────────────────
    EPS_PART1 = 0.3
    xt_int = xt_int_base.clone().requires_grad_(True)
    xt_ic  = xt_ic_base.clone()

    def loss_fn_part1(model):
        u  = model(xt_int)
        du = torch.autograd.grad(u, xt_int, torch.ones_like(u), create_graph=True)[0]
        u_x  = du[:, 0:1]
        u_t  = du[:, 1:2]
        u_xx = torch.autograd.grad(u_x, xt_int, torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
        pde = torch.mean((u_t + u * u_x - NU * u_xx)**2)
        ic  = torch.mean((model(xt_ic) - torch.sin(np.pi * xt_ic[:, 0:1])
                           - EPS_PART1 * torch.sin(np.pi * xt_ic[:, 0:1])**2)**2)
        bc  = torch.mean(model(xt_bc)**2)
        return pde + ic + bc

    def grad_norm(model, loss_fn):
        loss = loss_fn(model)
        gs = torch.autograd.grad(loss, model.parameters())
        return torch.cat([g.reshape(-1) for g in gs]).norm().item()

    m = Model([5], 'tanh', in_features=2)
    losses, _ = train_nn('sgd', m, loss_fn_part1, 3000, 1e-3)
    plt.plot(losses); plt.grid(); plt.title("Part 1: SGD training loss"); plt.show()

    train_nn_newton(m, loss_fn_part1, xt_int, 2500, 1e-4)

    Nx_p, Nt_p = 300, 300
    x_p = torch.linspace(-1.0, 1.0, Nx_p)
    t_p = torch.linspace( 0.0, 1.0, Nt_p)
    Xp, Tp = torch.meshgrid(x_p, t_p, indexing='ij')
    xt_plot = torch.stack([Xp.flatten(), Tp.flatten()], dim=1)

    with torch.no_grad():
        u_model = m(xt_plot).numpy().reshape(Nx_p, Nt_p)

    u_exact = burgers_exact(Xp.numpy(), Tp.numpy(), NU, eps=EPS_PART1, N_modes=200)
    symm_m  = apply_phi(m)
    train_nn_newton(symm_m, loss_fn_part1, xt_int, 3000, 1e-3)

    with torch.no_grad():
        u_symm = symm_m(xt_plot).numpy().reshape(Nx_p, Nt_p)

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for ax, U, title in zip(axes, [u_model, u_symm, u_exact],
                            [f"Saddle Point 1\n|∇L|={grad_norm(m, loss_fn_part1):.4e}",
                             f"Saddle Point 2\n|∇L|={grad_norm(symm_m, loss_fn_part1):.4e}",
                             "Exact Solution"]):
        im = ax.imshow(U, origin='lower', aspect='auto', extent=[0.0, 1.0, -1.0, 1.0], cmap='RdBu_r')
        ax.contour(U, levels=10, origin='lower', extent=[0.0, 1.0, -1.0, 1.0],
                   colors='black', linewidths=0.3)
        ax.set_title(title); ax.set_xlabel('t'); ax.set_ylabel('x')
    plt.tight_layout()
    plt.show()

    # ── Part 2: symmetry breaking under IC offset ─────────────────────────────
    random.seed(1); np.random.seed(1); torch.manual_seed(1)

    Nx2, Nt2 = 8, 8
    xx2 = torch.linspace(-1.0, 1.0, Nx2)
    tt2 = torch.linspace(0.05, 1.0, Nt2)
    X2, T2 = torch.meshgrid(xx2, tt2, indexing='ij')
    xt_int2 = torch.stack([X2.flatten(), T2.flatten()], dim=1).requires_grad_(True)
    xt_ic2  = torch.stack([x_ic, torch.zeros_like(x_ic)], dim=1)

    def loss_fn_part2(model, eps=0.0):
        u  = model(xt_int2)
        du = torch.autograd.grad(u, xt_int2, torch.ones_like(u), create_graph=True)[0]
        u_x  = du[:, 0:1]
        u_t  = du[:, 1:2]
        u_xx = torch.autograd.grad(u_x, xt_int2, torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
        pde = torch.mean((u_t + u * u_x - NU * u_xx)**2)
        ic  = torch.mean((model(xt_ic2) - torch.sin(np.pi * xt_ic2[:, 0:1]) - eps)**2)
        bc  = torch.mean(model(xt_bc)**2)
        return pde + ic + bc

    def grad_norm2(model, eps=0.0):
        loss = loss_fn_part2(model, eps)
        gs = torch.autograd.grad(loss, model.parameters())
        return torch.cat([g.reshape(-1) for g in gs]).norm().item()

    best_m, best_gn = None, float('inf')
    for s in range(12):
        torch.manual_seed(s * 19 + 3)
        m2 = Model([3], 'tanh', in_features=2)
        optimizer = torch.optim.Adam(m2.parameters(), lr=1e-3)
        for _ in range(s * 150):
            optimizer.zero_grad(); loss_fn_part2(m2, 0.0).backward(); optimizer.step()
        train_nn_newton(m2, lambda m=m2: loss_fn_part2(m, 0.0), xt_int2, 150, 2e-2)
        gn = grad_norm2(m2, 0.0)
        if gn < best_gn:
            best_gn, best_m = gn, copy.deepcopy(m2)

    eps_values = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    branch_plus, branch_minus = [], []
    prev_plus = prev_minus = copy.deepcopy(best_m)

    for eps in eps_values:
        m_p = copy.deepcopy(prev_plus)
        train_nn_newton(m_p, lambda m=m_p, e=eps: loss_fn_part2(m, e), xt_int2, 100, 2e-2)
        branch_plus.append(copy.deepcopy(m_p)); prev_plus = m_p

        m_n = copy.deepcopy(prev_minus)
        train_nn_newton(m_n, lambda m=m_n, e=eps: loss_fn_part2(m, -e), xt_int2, 100, 2e-2)
        branch_minus.append(copy.deepcopy(m_n)); prev_minus = m_n

    print("\n" + "=" * 82)
    print(f"{'eps':>5}  {'|grad L_+eps(θ+)|':>18}  {'|grad L_-eps(Φ(θ+))|':>22}  {'|grad L_-eps(θ-)|':>18}")
    print("=" * 82)
    for eps, mp, mn in zip(eps_values, branch_plus, branch_minus):
        phi_p = apply_phi(mp)
        print(f"{eps:5.2f}  {grad_norm2(mp, eps):18.4e}  {grad_norm2(phi_p, -eps):22.4e}  {grad_norm2(mn, -eps):18.4e}")

    x_pl  = torch.linspace(-1.0, 1.0, 200)
    t_fix = 0.5 * torch.ones_like(x_pl)
    xt_pl = torch.stack([x_pl, t_fix], dim=1)
    cmap  = plt.cm.viridis(np.linspace(0, 1, len(eps_values)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Burgers PINN: symmetry-breaking under IC offset ε (Part 2)')
    for i, (eps, mp, mn) in enumerate(zip(eps_values, branch_plus, branch_minus)):
        with torch.no_grad():
            u_p = mp(xt_pl).numpy().ravel()
            u_n = mn(xt_pl).numpy().ravel()
            u_phi = apply_phi(mp)(xt_pl).numpy().ravel()
        axes[0].plot(x_pl.numpy(), u_p, '-',  color=cmap[i], label=f'ε={eps:.2f} (+)')
        axes[0].plot(x_pl.numpy(), u_n, '--', color=cmap[i], label=f'ε={eps:.2f} (−)')
        axes[1].plot(x_pl.numpy(), u_phi, '-',  color=cmap[i], label=f'Φ(θ+(ε={eps:.2f}))')
        axes[1].plot(x_pl.numpy(), u_n,   '--', color=cmap[i])
    for ax in axes:
        ax.axhline(0, color='k', lw=0.5); ax.grid(True)
    axes[0].set_title('Critical branches: L_{+ε} (solid), L_{-ε} (dashed)')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('u(x, t=0.5)')
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].set_title('Φ(θ_+(ε)) (solid) vs θ_-(ε) (dashed)')
    axes[1].set_xlabel('x'); axes[1].legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig('burgers_symmetry.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    main()

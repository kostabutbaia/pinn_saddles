import copy
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
import matplotlib.pyplot as plt

from core.eng import build_energy_gram, line_search
from core.anim import create_anim_gif

def get_precond_path_lr_search(
        x_train: torch.Tensor,
        model1: nn.Module,
        model2: nn.Module,
        num_pivots: int,
        loss_fn,
        k_spring: float,
        epochs: int,

        make_gif: bool,
        gif_name: str = None
) -> list[nn.Module]:
    
    vec_a = parameters_to_vector(model1.parameters()).detach()
    vec_b = parameters_to_vector(model2.parameters()).detach()

    frames = []

    pivots = []
    alphas = np.linspace(0, 1, num_pivots+2)
    alphas = alphas

    for alpha in alphas:
        pivots.append((1-alpha)*vec_a + alpha*vec_b)

    for epoch in range(epochs):
        losses = []
        grads = []
        for p in pivots:
            loss_val, grad_vec = get_loss_grad(p, loss_fn, model1)
            losses.append(loss_val)
            grads.append(grad_vec)
            
        new_pivots = []
        avg_lr = 0
        for i in range(1, num_pivots+1):
            tau = pivots[i+1] - pivots[i] if losses[i+1] > losses[i-1] else pivots[i] - pivots[i-1]
            tau = tau / (tau.norm() + 1e-12)

            m = copy.deepcopy(model1)
            vector_to_parameters(pivots[i], m.parameters())
            G = build_energy_gram(m, x_train, torch.tensor([[0.0],[2.0]], dtype=x_train.dtype))
            natural_grad = torch.linalg.lstsq(G, grads[i].unsqueeze(1)).solution
            natural_grad = natural_grad.squeeze()

            grad_para = torch.dot(natural_grad, tau) * tau
            F_L_perp = -(natural_grad - grad_para)

            d_prev = (pivots[i] - pivots[i-1]).norm()
            d_next = (pivots[i+1] - pivots[i]).norm()
            Fs = -k_spring * (d_prev - d_next)
            F_S_para = Fs * tau

            lr = line_search(m, loss_fn, natural_grad)
            step = (lr*F_L_perp + F_S_para)
            lr = lr_search(pivots[i], step, loss_fn, model1)
            avg_lr += lr/num_pivots
            new_pivots.append((pivots[i] + lr*step).detach().clone())
            
        new_pivots = [pivots[0]] + new_pivots + [pivots[-1]]
        pivots = new_pivots
        if make_gif and epoch%1 == 0:
            print(f'Epoch {epoch}, Average lr: {avg_lr}')
            alphas = np.linspace(0, 1, num_pivots+2)
            errors = [loss_fn(model).item() for model in pivots_to_models(pivots, model1)]
            frames.append((alphas, errors))

    if make_gif:
        create_anim_gif(gif_name, frames)
  
    return pivots_to_models(pivots, model1)

def get_path_lr_search(
        model1: nn.Module,
        model2: nn.Module,
        num_pivots: int,
        loss_fn,
        k_spring: float,
        epochs: int,

        make_gif: bool,
        gif_name: str = None
) -> list[nn.Module]:
    
    vec_a = parameters_to_vector(model1.parameters()).detach()
    vec_b = parameters_to_vector(model2.parameters()).detach()

    frames = []
    # 0-0.2-0.8-1
    pivots = []
    alphas = np.linspace(0, 1, num_pivots+2)

    for alpha in alphas:
        pivots.append((1-alpha)*vec_a + alpha*vec_b)

    for epoch in range(epochs):
        losses = []
        grads = []
        for p in pivots:
            loss_val, grad_vec = get_loss_grad(p, loss_fn, model1)
            losses.append(loss_val)
            grads.append(grad_vec)
            
        new_pivots = []
        avg_lr = 0
        steps = []
        for i in range(1, num_pivots+1):
            tau = pivots[i+1] - pivots[i] if losses[i+1] > losses[i-1] else pivots[i] - pivots[i-1]
            tau = tau / (tau.norm() + 1e-12)

            grad_para = torch.dot(grads[i], tau) * tau
            F_L_perp = -(grads[i] - grad_para)

            d_prev = (pivots[i] - pivots[i-1]).norm()
            d_next = (pivots[i+1] - pivots[i]).norm()
            Fs = -k_spring * (d_prev - d_next)
            F_S_para = Fs * tau

            step = (F_L_perp + F_S_para)
            lr = lr_search(pivots[i], step, loss_fn, model1)
            avg_lr += lr/num_pivots
            steps.append(step)
            # new_pivots.append((pivots[i] + lr*step).detach().clone())
        for i in range(1, num_pivots+1):
            new_pivots.append((pivots[i] + 1e-3*steps[i-1]).detach().clone())
        new_pivots = [pivots[0]] + new_pivots + [pivots[-1]]
        pivots = new_pivots
        if make_gif and epoch%1 == 0:
            print(f'Epoch {epoch}, Average lr: {avg_lr}')
            alphas = np.linspace(0, 1, num_pivots+2)
            errors = [loss_fn(model).item() for model in pivots_to_models(pivots, model1)]
            frames.append((alphas, errors))

    if make_gif:
        create_anim_gif(gif_name, frames)
  
    return pivots_to_models(pivots, model1)

def lr_search(pivot, step, loss_fn, nn_model):
    eta_candidates = torch.logspace(np.log10(1e-19), np.log10(1000), steps=20)
    m = copy.deepcopy(nn_model)
    best_loss = None
    best_eta = 1

    for eta in eta_candidates:
        vector_to_parameters(pivot + eta*step, m.parameters())
        curr_loss = loss_fn(m)
        if best_loss is None or curr_loss < best_loss:
            best_loss = curr_loss
            best_eta = eta
    
    return best_eta

def get_path(
        model1: nn.Module,
        model2: nn.Module,
        num_pivots: int,
        loss_fn,
        k_spring: float,
        cycles: list[tuple[int, int]],

        make_gif: bool,
        gif_name: str = None
) -> list[nn.Module]:
    
    vec_a = parameters_to_vector(model1.parameters()).detach()
    vec_b = parameters_to_vector(model2.parameters()).detach()

    frames = []

    pivots = []
    alphas = np.linspace(0, 1, num_pivots+2)
    alphas = alphas

    for alpha in alphas:
        pivots.append((1-alpha)*vec_a + alpha*vec_b)

    for i, cycle in enumerate(cycles):
        print(f"[Cycle {i+1}]  Epochs = {cycle[0]}  |  Learning Rate = {cycle[1]}")
        for cycle_epoch in range(cycle[0]):
            losses = []
            grads = []
            for p in pivots:
                loss_val, grad_vec = get_loss_grad(p, loss_fn, model1)
                losses.append(loss_val)
                grads.append(grad_vec)
            
            new_pivots = []
            for i in range(1, num_pivots+1):
                tau = pivots[i+1] - pivots[i] if losses[i+1] > losses[i-1] else pivots[i] - pivots[i-1]
                tau = tau / (tau.norm() + 1e-12)

                grad_para = torch.dot(grads[i], tau) * tau
                F_L_perp = -(grads[i] - grad_para)

                d_prev = (pivots[i] - pivots[i-1]).norm()
                d_next = (pivots[i+1] - pivots[i]).norm()
                Fs = -k_spring * (d_prev - d_next)
                F_S_para = Fs * tau

                step = cycle[1] * (F_L_perp + F_S_para)
                new_pivots.append((pivots[i] + step).detach().clone())
            
            new_pivots = [pivots[0]] + new_pivots + [pivots[-1]]
            pivots = new_pivots
            if make_gif and cycle_epoch%20 == 0:
                print(f'Epoch {cycle_epoch}/{cycle[0]}')
                alphas = np.linspace(0, 1, num_pivots+2)
                errors = [loss_fn(model).item() for model in pivots_to_models(pivots, model1)]
                frames.append((alphas, errors))
    if make_gif:
        create_anim_gif(gif_name, frames, 0, 0.1)
  
    return pivots_to_models(pivots, model1)

def get_loss_grad(vec: torch.Tensor, loss_fn, model: nn.Module) -> tuple[float, torch.Tensor]:
    temp_model = copy.deepcopy(model)
    vector_to_parameters(vec, temp_model.parameters())
    temp_model.zero_grad()
    loss = loss_fn(temp_model)
    loss.backward()
    grad_vec = parameters_to_vector([p.grad for p in temp_model.parameters()])
    return float(loss.item()), grad_vec.detach()

def pivots_to_models(pivots: list, model: nn.Module) -> list[nn.Module]:
    models = []
    for p in pivots:
        m = copy.deepcopy(model)
        vector_to_parameters(p, m.parameters())
        models.append(m)
    return models

def plot_distance_between_pivots(pivots: list[nn.Module]) -> None:
    distances = []

    for i in range(len(pivots)-1):
        pivot_i = parameters_to_vector(pivots[i].parameters()).detach()
        pivot_i_next = parameters_to_vector(pivots[i+1].parameters()).detach()

        distances.append((pivot_i_next-pivot_i).norm().item())

    pivot_first = parameters_to_vector(pivots[0].parameters()).detach()
    pivot_last = parameters_to_vector(pivots[-1].parameters()).detach()
    plt.plot(distances)

    plt.axhline(y=(pivot_last - pivot_first).norm().item()/len(pivots), color='r', linestyle='--',)
    plt.ylim(0, (pivot_last - pivot_first).norm().item())
    plt.grid()
    plt.show()

def get_path_bezier(
        model1: nn.Module,
        model2: nn.Module,
        loss_fn,
        epochs: int,
        lr: float,
        amount: int,  # number of t points sampled along [0,1]

        make_gif: bool = False,
        gif_name: str = None
) -> list[nn.Module]:
    """
    Finds the Bezier control point p minimizing:
        integral_0^1 ( L(phi_p(t)) - L(theta1) )^2 dt
    where phi_p(t) = (1-t)^2 * theta1 + 2t(1-t) * p + t^2 * theta2.

    Penalizes departure from the initial loss L(theta1) along the curve;
    if theta1, theta2 are connected modes, the optimal value should be ~0.
    """
    theta1 = parameters_to_vector(model1.parameters()).detach()
    theta2 = parameters_to_vector(model2.parameters()).detach()

    # Reference loss value L(theta1), held fixed throughout
    l_theta1, _ = get_loss_grad(theta1, loss_fn, model1)

    p = ((theta1 + theta2) / 2).clone()  # init control point at midpoint

    ts = np.linspace(0.0, 1.0, amount)

    frames = []
    for epoch in range(epochs):
        total_obj = 0.0
        grad_accum = torch.zeros_like(p)

        for t in ts:
            c1 = (1 - t) ** 2
            c2 = 2 * t * (1 - t)
            c3 = t ** 2

            phi_t = c1 * theta1 + c2 * p + c3 * theta2

            l_phi, grad_phi = get_loss_grad(phi_t, loss_fn, model1)
            diff = l_phi - l_theta1

            total_obj += diff ** 2

            # d/dp (L(phi_t) - L(theta1))^2 = 2 * diff * dL/dphi_t * dphi_t/dp
            #                               = 2 * diff * grad_phi * c2
            grad_accum += 2 * diff * c2 * grad_phi

        # Riemann-sum approximation of the integral over t in [0,1]
        objective = total_obj / len(ts)
        grad_accum = grad_accum / len(ts)

        p = (p - lr * grad_accum).detach().clone()

        if make_gif and epoch % max(1, epochs // 50) == 0:
            errors = []
            for a in ts:
                c1a, c2a, c3a = (1 - a) ** 2, 2 * a * (1 - a), a ** 2
                phi_a = c1a * theta1 + c2a * p + c3a * theta2
                m = copy.deepcopy(model1)
                vector_to_parameters(phi_a, m.parameters())
                errors.append(loss_fn(m).item())
            frames.append((ts, errors))

        if epoch % max(1, epochs // 50) == 0:
            print(f'Epoch {epoch}/{epochs}  objective (Eq.5)={objective:.6e}')

    if make_gif:
        create_anim_gif(gif_name, frames)

    control_points = []
    for a in ts:
        c1a, c2a, c3a = (1 - a) ** 2, 2 * a * (1 - a), a ** 2
        control_points.append(c1a * theta1 + c2a * p + c3a * theta2)

    return pivots_to_models(control_points, model1)
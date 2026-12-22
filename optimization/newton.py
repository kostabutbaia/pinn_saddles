import torch
import torch.nn as nn
import copy

from core.eng import line_search, build_energy_gram

def parameters_to_vector(model: nn.Module):
    return torch.cat([p.view(-1) for p in model.parameters()])

def vector_to_parameters(vec, model: nn.Module):
    pointer = 0
    for p in model.parameters():
        num_param = p.numel()
        p.data = vec[pointer:pointer+num_param].view_as(p).data
        pointer += num_param

def get_hessian(loss_fn, model):
    params = [p for p in model.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in params)
    
    loss = loss_fn(model)
    
    grads = torch.autograd.grad(loss, params, create_graph=True)
    grad_vector = torch.cat([g.reshape(-1) for g in grads])
    
    hessian = torch.zeros(num_params, num_params)
    
    for i in range(num_params):
        grad2 = torch.autograd.grad(grad_vector[i], params, retain_graph=True)
        grad2_vector = torch.cat([g.reshape(-1) for g in grad2])
        hessian[i] = grad2_vector.detach()
    
    return hessian


def train_nn_newton(model: nn.Module, loss_fn, x_train, num_epochs: int, lr: float):
    params = list(model.parameters())
    losses = []
    grad_mags = []

    for epoch in range(num_epochs):
        # Compute loss
        loss = loss_fn(model)
        losses.append(loss.item())

        # ---- Gradient using autograd.grad ----
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = torch.cat([g.reshape(-1) for g in grads])
        grad_mags.append(torch.norm(grad_vec).item())

        # ---- Hessian (provided function) ----
        H = get_hessian(loss_fn, model)
        # H = torch.eye(len(grad_vec))
        # H = build_energy_gram(model, x_train, torch.tensor([[0.0],[1.0]], dtype=x_train.dtype))

        # Damping for numerical stability
        eps = 1e-9
        H_damped = H + eps * torch.eye(H.shape[0], device=H.device)

        # Solve H * delta = grad
        delta = torch.linalg.lstsq(H_damped, grad_vec.unsqueeze(1)).solution
        delta = delta.squeeze()

        # Parameter vector
        theta = parameters_to_vector(model)

        # lr = line_search(model, loss_fn, delta)

        # Newton update
        new_theta = theta - lr * delta

        # Write updated parameters back
        vector_to_parameters(new_theta, model)
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, grad: {torch.norm(grad_vec)}, lr: {lr}")

    return losses, grad_mags

def train_nn_newton_md(model: nn.Module, loss_fn, x_train, num_epochs: int, lr: float):
    params = list(model.parameters())
    losses = []
    models = []

    for epoch in range(num_epochs):
        # Compute loss
        loss = loss_fn(model)
        losses.append(loss.item())

        # ---- Gradient using autograd.grad ----
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = torch.cat([g.reshape(-1) for g in grads])

        # ---- Hessian (provided function) ----
        H = get_hessian(loss_fn, model)
        # H = torch.eye(len(grad_vec))
        # H = build_energy_gram(model, x_train, torch.tensor([[0.0],[1.0]], dtype=x_train.dtype))

        # Damping for numerical stability
        eps = 1e-9
        H_damped = H + eps * torch.eye(H.shape[0], device=H.device)

        # Solve H * delta = grad
        delta = torch.linalg.lstsq(H_damped, grad_vec.unsqueeze(1)).solution
        delta = delta.squeeze()

        # Parameter vector
        theta = parameters_to_vector(model)

        # lr = line_search(model, loss_fn, delta)

        # Newton update
        new_theta = theta - lr * delta

        # Write updated parameters back
        vector_to_parameters(new_theta, model)
        models.append(copy.deepcopy(model))
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, grad: {torch.norm(grad_vec)}, lr: {lr}")

    return models, losses

def train_nn_gauss_newton_md(model: nn.Module, loss_fn, x_train, num_epochs: int, lr: float):
    params = list(model.parameters())
    losses = []
    models = []

    for epoch in range(num_epochs):
        # Compute loss
        loss = loss_fn(model)
        losses.append(loss.item())

        # ---- Gradient using autograd.grad ----
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = torch.cat([g.reshape(-1) for g in grads])

        # ---- Hessian (provided function) ----
        # H = get_hessian(loss_fn, model)
        # H = torch.eye(len(grad_vec))
        H = build_energy_gram(model, x_train, torch.tensor([[0.0],[1.0]], dtype=x_train.dtype))

        # Damping for numerical stability
        eps = 1e-9
        H_damped = H + eps * torch.eye(H.shape[0], device=H.device)

        # Solve H * delta = grad
        delta = torch.linalg.lstsq(H_damped, grad_vec.unsqueeze(1)).solution
        delta = delta.squeeze()

        # Parameter vector
        theta = parameters_to_vector(model)

        lr = line_search(model, loss_fn, delta)

        # Newton update
        new_theta = theta - lr * delta

        # Write updated parameters back
        vector_to_parameters(new_theta, model)
        if (epoch + 1) % 2 == 0:
            models.append(copy.deepcopy(model))
        if (epoch + 1) % 1 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, grad: {torch.norm(grad_vec)}, lr: {lr}")

    return models, losses

def train_nn_saddle_free_newton(model: nn.Module, loss_fn, x_train, num_epochs: int, lr: float):
    params = list(model.parameters())
    losses = []
    grad_mags = []

    for epoch in range(num_epochs):
        # Compute loss
        loss = loss_fn(model)
        losses.append(loss.item())

        # ---- Gradient using autograd.grad ----
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = torch.cat([g.reshape(-1) for g in grads])
        grad_mags.append(torch.norm(grad_vec).item())

        # ---- Hessian (provided function) ----
        H = get_hessian(loss_fn, model)
        evals, evecs = torch.linalg.eigh(H)

        # 2. Absolute value of eigenvalues + damping
        # The paper suggests choosing damping to maximize improvement
        abs_evals = torch.abs(evals) + 1e-4 

        # 3. Reconstruct |H|
        H_damped = evecs @ torch.diag(abs_evals) @ evecs.T

        # Solve H * delta = grad
        delta = torch.linalg.lstsq(H_damped, grad_vec.unsqueeze(1)).solution
        delta = delta.squeeze()

        # Parameter vector
        theta = parameters_to_vector(model)

        # lr = line_search(model, loss_fn, delta)

        # Newton update
        new_theta = theta - lr * delta

        # Write updated parameters back
        vector_to_parameters(new_theta, model)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, grad: {torch.norm(grad_vec)}, lr: {lr}")

    return losses, grad_mags

def train_nn_saddle_free_newton_md(model: nn.Module, loss_fn, x_train, num_epochs: int, lr: float):
    params = list(model.parameters())
    losses = []
    grad_mags = []
    models = []

    for epoch in range(num_epochs):
        # Compute loss
        loss = loss_fn(model)
        losses.append(loss.item())

        # ---- Gradient using autograd.grad ----
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = torch.cat([g.reshape(-1) for g in grads])
        grad_mags.append(torch.norm(grad_vec).item())

        # ---- Hessian (provided function) ----
        H = get_hessian(loss_fn, model)
        evals, evecs = torch.linalg.eigh(H)

        # 2. Absolute value of eigenvalues + damping
        # The paper suggests choosing damping to maximize improvement
        abs_evals = torch.abs(evals) + 1e-4 

        # 3. Reconstruct |H|
        H_damped = evecs @ torch.diag(abs_evals) @ evecs.T

        # Solve H * delta = grad
        delta = torch.linalg.lstsq(H_damped, grad_vec.unsqueeze(1)).solution
        delta = delta.squeeze()

        # Parameter vector
        theta = parameters_to_vector(model)

        # lr = line_search(model, loss_fn, delta)

        # Newton update
        new_theta = theta - lr * delta
        
        # Write updated parameters back
        vector_to_parameters(new_theta, model)
        models.append(copy.deepcopy(model))
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, grad: {torch.norm(grad_vec)}, lr: {lr}")

    return models, losses
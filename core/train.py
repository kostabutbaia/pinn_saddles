import torch
import numpy as np
import copy

from torch import nn

def train_nn_gd_md(model: nn.Module, loss_fn, num_epochs: int, lr: float) -> None:
    losses = []
    models = []

    for epoch in range(num_epochs):
        loss = loss_fn(model)
        losses.append(loss.item())
        grads = torch.autograd.grad(loss, model.parameters())

        with torch.no_grad():
            for param, grad in zip(model.parameters(), grads):
                param -= lr * grad
        if (epoch + 1) % 10 == 0:
            models.append(copy.deepcopy(model))
        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.12f}, lr: {lr}')
        if loss.item() < 1e-2:
            break

    return models, losses

def train_nn_gd(model: nn.Module, loss_fn, num_epochs: int, lr: float) -> None:
    losses = []

    for epoch in range(num_epochs):
        loss = loss_fn(model)
        losses.append(loss.item())
        grads = torch.autograd.grad(loss, model.parameters())
        grad_vec = torch.cat([g.reshape(-1) for g in grads])

        with torch.no_grad():
            for param, grad in zip(model.parameters(), grads):
                param -= lr * grad

        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.12f}, grad: {torch.norm(grad_vec)}')

    return losses

def train_nn(optim: str, model: nn.Module, loss_fn, num_epochs: int, lr: float) -> None:
    if optim == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    losses = []
    models = []

    for epoch in range(num_epochs):
        # Forward pass
        loss = loss_fn(model)
        # Backward pass and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if (epoch + 1) % 100 == 0:
            models.append(copy.deepcopy(model))
            # conds.append(get_cond_num(loss_fn, model))
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item()}')

    return losses, models

def train_nn_lr_search(model: nn.Module, loss_fn, num_epochs: int) -> None:
    losses = []

    for epoch in range(num_epochs):
        loss = loss_fn(model)
        grads = torch.autograd.grad(loss, model.parameters())

        lr = lr_search(model, grads, loss_fn)

        with torch.no_grad():
            for param, grad in zip(model.parameters(), grads):
                param -= lr * grad

        if (epoch + 1) % 1 == 0:
            losses.append(loss.item())
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.12f}, lr: {lr}')

    return losses

def lr_search(model, grads, loss_fn):
    eta_candidates = torch.logspace(np.log10(1e-5), np.log10(1), steps=20)
    best_loss = None
    best_eta = 1

    for eta in eta_candidates:
        with torch.no_grad():
            for param, grad in zip(model.parameters(), grads):
                param -= eta * grad

        curr_loss = loss_fn(model)

        with torch.no_grad():
            for param, grad in zip(model.parameters(), grads):
                param += eta * grad

        if best_loss is None or curr_loss < best_loss:
            best_loss = curr_loss
            best_eta = eta
    
    return best_eta
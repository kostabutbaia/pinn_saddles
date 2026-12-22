from torch import nn
import torch
import numpy as np

def interpolate_model(model1: nn.Module, model2: nn.Module, t: float) -> nn.Module:
    model_interp = Model(model1._hidden_layers, model1._activation)
    with torch.no_grad():
        for p1, p2, p_interp in zip(model1.parameters(), model2.parameters(), model_interp.parameters()):
            p_interp.copy_((1 - t) * p1 + t * p2)
    return model_interp

def get_lin_interp(loss_fn, model1: nn.Module, model2: nn.Module, count: int) -> tuple[list[float], list[nn.Module]]:
    t_space = np.linspace(0, 1, count)
    losses = []
    models = []
    for t in t_space:
         model = interpolate_model(model1, model2, t)
         models.append(model)
         loss = loss_fn(model).item()
         losses.append(loss)
    return losses, models

class Model(nn.Module):
    def __init__(self, hidden_layers, activation, in_features=1, out_features=1):
        super().__init__()
        if activation == 'tanh':
            activation = nn.Tanh()
        elif activation == 'relu':
            activation = nn.ReLU()
        elif activation == 'sin':
            Sine = type('Sine', (nn.Module,), {'forward': lambda self, x: torch.sin(x)})
            activation = Sine()
        elif activation == 'sigmoid':
            activation = nn.Sigmoid()
        elif activation == 'gelu':
            activation = nn.GELU()

        self._activation = activation
        self._hidden_layers = hidden_layers
        
        layer_sizes = [in_features] + hidden_layers + [out_features]
        layers = []

        for i in range(len(layer_sizes) - 2):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            layers.append(activation)
        
        layers.append(nn.Linear(layer_sizes[-2], layer_sizes[-1]))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def add_zero_node(model: Model, n: int):
    """
    Inserts a node with all-zero weights and zero bias into a single-hidden-layer Model.
    
    Parameters:
        model: An instance of Model initialized with hidden_layers=[N]
        n: The index position where the new node should be inserted (0 <= n <= current_N)
    """
    # Extract the two linear layers from self.net (layer 0 and layer 2)
    l1 = model.net[0]  # nn.Linear(in_features, N)
    l2 = model.net[2]  # nn.Linear(N, out_features)

    assert isinstance(l1, nn.Linear) and isinstance(l2, nn.Linear), "Expected a single hidden layer model."
    assert 0 <= n <= l1.out_features, f"Position n={n} out of bounds for layer size {l1.out_features}."

    in_dim = l1.in_features
    old_hidden_dim = l1.out_features
    out_dim = l2.out_features
    device = l1.weight.device
    dtype = l1.weight.dtype

    # Create new linear layers with updated dimensions
    new_l1 = nn.Linear(in_dim, old_hidden_dim + 1, bias=(l1.bias is not None)).to(device=device, dtype=dtype)
    new_l2 = nn.Linear(old_hidden_dim + 1, out_dim, bias=(l2.bias is not None)).to(device=device, dtype=dtype)

    with torch.no_grad():
        # --- Layer 1 (Input -> Hidden) ---
        # Insert zero row for weights: shape becomes (N + 1, in_features)
        zero_row = torch.zeros((1, in_dim), device=device, dtype=dtype)
        new_l1.weight.data = torch.cat([l1.weight[:n], zero_row, l1.weight[n:]], dim=0)

        # Insert zero for bias if applicable
        if l1.bias is not None:
            zero_bias = torch.zeros(1, device=device, dtype=dtype)
            new_l1.bias.data = torch.cat([l1.bias[:n], zero_bias, l1.bias[n:]], dim=0)

        # --- Layer 2 (Hidden -> Output) ---
        # Insert zero column for weights: shape becomes (out_features, N + 1)
        zero_col = torch.zeros((out_dim, 1), device=device, dtype=dtype)
        new_l2.weight.data = torch.cat([l2.weight[:, :n], zero_col, l2.weight[:, n:]], dim=1)

        # Output layer bias remains unchanged
        if l2.bias is not None:
            new_l2.bias.data = l2.bias.data.clone()

    # Reconstruct self.net and update internal state
    model.net[0] = new_l1
    model.net[2] = new_l2
    model._hidden_layers[0] += 1

    return model

def duplicate_node(model, source_idx: int, target_idx: int):
    """
    Duplicates a neuron at position `source_idx` and inserts it at `target_idx`
    in a single-hidden-layer Model.
    
    Parameters:
        model: An instance of Model initialized with hidden_layers=[N]
        source_idx: The index of the neuron to duplicate (0 <= source_idx < current_N)
        target_idx: The index position where the new duplicate neuron should be inserted (0 <= target_idx <= current_N)
    """
    l1 = model.net[0]  # nn.Linear(in_features, N)
    l2 = model.net[2]  # nn.Linear(N, out_features)

    assert isinstance(l1, nn.Linear) and isinstance(l2, nn.Linear), "Expected a single hidden layer model."
    assert 0 <= source_idx < l1.out_features, f"Source index {source_idx} out of bounds."
    assert 0 <= target_idx <= l1.out_features, f"Target index {target_idx} out of bounds."

    in_dim = l1.in_features
    old_hidden_dim = l1.out_features
    out_dim = l2.out_features
    device = l1.weight.device
    dtype = l1.weight.dtype

    # Create new linear layers with updated dimensions
    new_l1 = nn.Linear(in_dim, old_hidden_dim + 1, bias=(l1.bias is not None)).to(device=device, dtype=dtype)
    new_l2 = nn.Linear(old_hidden_dim + 1, out_dim, bias=(l2.bias is not None)).to(device=device, dtype=dtype)

    with torch.no_grad():
        # --- Layer 1 (Input -> Hidden) ---
        # Copy the weight row from source_idx
        dup_weight = l1.weight[source_idx:source_idx + 1].clone()  # Shape: (1, in_features)
        new_l1.weight.data = torch.cat([l1.weight[:target_idx], dup_weight, l1.weight[target_idx:]], dim=0)

        # Copy bias from source_idx if applicable
        if l1.bias is not None:
            dup_bias = l1.bias[source_idx:source_idx + 1].clone()  # Shape: (1,)
            new_l1.bias.data = torch.cat([l1.bias[:target_idx], dup_bias, l1.bias[target_idx:]], dim=0)

        # --- Layer 2 (Hidden -> Output) ---
        # Scale outgoing weights of the source neuron by 0.5 to keep network output identical
        scaled_l2_weight = l2.weight.clone()
        scaled_l2_weight[:, source_idx] *= 0.5
        
        # Insert the identical 0.5-scaled outgoing column at target_idx
        dup_l2_col = scaled_l2_weight[:, source_idx:source_idx + 1].clone()  # Shape: (out_dim, 1)
        
        # Account for index shift if inserting target_idx relative to source_idx insertion
        new_l2.weight.data = torch.cat(
            [scaled_l2_weight[:, :target_idx], dup_l2_col, scaled_l2_weight[:, target_idx:]], dim=1
        )

        # Output layer bias remains unchanged
        if l2.bias is not None:
            new_l2.bias.data = l2.bias.data.clone()

    # Reconstruct self.net and update internal state
    model.net[0] = new_l1
    model.net[2] = new_l2
    model._hidden_layers[0] += 1

    return model

import torch
import torch.nn as nn

def duplicate_node_zero_outgoing(model, source_idx: int, target_idx: int):
    """
    Duplicates incoming weights/bias of a neuron at `source_idx` to `target_idx`,
    while setting the new neuron's outgoing weights to zero.
    
    Parameters:
        model: An instance of Model initialized with hidden_layers=[N]
        source_idx: The index of the neuron to duplicate (0 <= source_idx < current_N)
        target_idx: The index position where the new neuron should be inserted (0 <= target_idx <= current_N)
    """
    l1 = model.net[0]  # nn.Linear(in_features, N)
    l2 = model.net[2]  # nn.Linear(N, out_features)

    assert isinstance(l1, nn.Linear) and isinstance(l2, nn.Linear), "Expected a single hidden layer model."
    assert 0 <= source_idx < l1.out_features, f"Source index {source_idx} out of bounds."
    assert 0 <= target_idx <= l1.out_features, f"Target index {target_idx} out of bounds."

    in_dim = l1.in_features
    old_hidden_dim = l1.out_features
    out_dim = l2.out_features
    device = l1.weight.device
    dtype = l1.weight.dtype

    # Create new linear layers with updated dimensions
    new_l1 = nn.Linear(in_dim, old_hidden_dim + 1, bias=(l1.bias is not None)).to(device=device, dtype=dtype)
    new_l2 = nn.Linear(old_hidden_dim + 1, out_dim, bias=(l2.bias is not None)).to(device=device, dtype=dtype)

    with torch.no_grad():
        # --- Layer 1 (Input -> Hidden) ---
        # Copy incoming weights and bias directly from source_idx
        dup_weight = l1.weight[source_idx:source_idx + 1].clone()  # Shape: (1, in_dim)
        new_l1.weight.data = torch.cat([l1.weight[:target_idx], dup_weight, l1.weight[target_idx:]], dim=0)

        if l1.bias is not None:
            dup_bias = l1.bias[source_idx:source_idx + 1].clone()  # Shape: (1,)
            new_l1.bias.data = torch.cat([l1.bias[:target_idx], dup_bias, l1.bias[target_idx:]], dim=0)

        # --- Layer 2 (Hidden -> Output) ---
        # Source neuron outgoing weights remain completely unchanged
        # New duplicate gets a zero-column at target_idx
        zero_col = torch.zeros((out_dim, 1), device=device, dtype=dtype)
        new_l2.weight.data = torch.cat([l2.weight[:, :target_idx], zero_col, l2.weight[:, target_idx:]], dim=1)

        # Output layer bias remains unchanged
        if l2.bias is not None:
            new_l2.bias.data = l2.bias.data.clone()

    # Reconstruct self.net and update internal state
    model.net[0] = new_l1
    model.net[2] = new_l2
    model._hidden_layers[0] += 1

    return model

import torch
import torch.nn as nn


def swap_neurons(model, pos1: int, pos2: int):
    """
    Swaps two neurons at `pos1` and `pos2` in a single hidden layer MLP.

    Parameters:
        model: An instance of Model with hidden_layers=[N] where model.net[0] is
          l1 and model.net[2] is l2.
        pos1: Index of the first neuron (0 <= pos1 < N)
        pos2: Index of the second neuron (0 <= pos2 < N)
    """
    l1 = model.net[0]  # nn.Linear(in_features, N)
    l2 = model.net[2]  # nn.Linear(N, out_features)

    assert (
        isinstance(l1, nn.Linear) and isinstance(l2, nn.Linear)
    ), "Expected a single hidden layer model."
    N = l1.out_features
    assert (
        0 <= pos1 < N and 0 <= pos2 < N
    ), f"Indices {pos1} and {pos2} must be within [0, {N-1}]."

    if pos1 == pos2:
        return model

    with torch.no_grad():
        # --- Layer 1 (Input -> Hidden): Swap rows ---
        l1.weight[[pos1, pos2]] = l1.weight[[pos2, pos1]]
        if l1.bias is not None:
            l1.bias[[pos1, pos2]] = l1.bias[[pos2, pos1]]

        # --- Layer 2 (Hidden -> Output): Swap columns ---
        l2.weight[:, [pos1, pos2]] = l2.weight[:, [pos2, pos1]]

    return model
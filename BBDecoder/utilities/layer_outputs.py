from collections.abc import Mapping

import torch


def first_tensor(output):
    """
    Returns the main tensor of a layer or model output.

    Many layers return more than one value, such as nn.LSTM (output, state),
    nn.MultiheadAttention (output, weights) and Hugging Face models (a mapping).
    The first tensor is the main output in all of these.
    """
    if isinstance(output, torch.Tensor):
        return output

    if isinstance(output, Mapping):
        values = output.values()
    elif isinstance(output, (tuple, list)):
        values = output
    else:
        values = ()

    for value in values:
        if isinstance(value, (torch.Tensor, Mapping, tuple, list)):
            return first_tensor(value)
    raise TypeError(f"No tensor found in an output of type {type(output).__name__}.")


def replace_first_tensor(output, tensor):
    """Returns a tensor, tuple or list output with its first tensor replaced."""
    if isinstance(output, torch.Tensor):
        return tensor
    if type(output) in (tuple, list) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return type(output)([tensor, *output[1:]])
    return output

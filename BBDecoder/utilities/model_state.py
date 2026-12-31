from contextlib import contextmanager

import torch


@contextmanager
def evaluation_mode(model):
    """
    Runs a block of code with the model in evaluation mode, then restores the
    training flag of every submodule (so layers frozen by the user stay frozen).

    PyTorch's transformer fast path is switched off meanwhile. It computes a whole
    encoder layer in one operation, so hooks on the layers inside it would never run.
    """
    training_flags = [(module, module.training) for module in model.modules()]
    fast_path = torch.backends.mha.get_fastpath_enabled()
    model.eval()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        yield model
    finally:
        torch.backends.mha.set_fastpath_enabled(fast_path)
        for module, flag in training_flags:
            module.training = flag


def batched_input_size(input_size):
    """
    Returns input_size as a tuple that includes the batch dimension.

    Sizes with four or more dimensions are taken to include the batch already.
    Shorter sizes, such as (3, 32, 32), get a batch dimension of 1.
    """
    size = tuple(input_size)
    if len(size) < 4:
        size = (1,) + size
    return size

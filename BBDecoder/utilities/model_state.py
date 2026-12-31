from contextlib import contextmanager


@contextmanager
def evaluation_mode(model):
    """
    Runs a block of code with the model in evaluation mode, then restores the
    training flag of every submodule (so layers frozen by the user stay frozen).
    """
    training_flags = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield model
    finally:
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

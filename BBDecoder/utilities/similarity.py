import torch
import torch.nn.functional as F


def _flatten_across(tensor, dim):
    """Returns [batch_size, size of dim, everything else], keeping dim intact."""
    if tensor.dim() < 3:
        raise ValueError(f"Expected at least 3 dimensions, got shape {tuple(tensor.shape)}.")
    if dim % tensor.dim() == 0:
        raise ValueError("dim must not be the batch dimension.")
    return tensor.movedim(dim, 1).flatten(2)


def _off_diagonal_sum(matrix):
    """Sums a [batch_size, n, n] matrix without its diagonal."""
    diagonal = torch.diagonal(matrix, dim1 = 1, dim2 = 2)
    return matrix.sum(dim = (1, 2)) - diagonal.sum(dim = 1)


def cosine_similarity(tensor, dim):
    """
    Calculates the average pairwise cosine similarity across a dimension.

    Args:
        tensor: A tensor of shape [batch_size, ...], such as [batch_size, channels, height, width].
        dim: The dimension to calculate the similarity across.

    Returns:
        A 1D tensor of shape [batch_size]. 1 means that all slices along dim point the same way.
    """
    slices = F.normalize(_flatten_across(tensor, dim), dim = -1)  # [batch_size, n, rest]
    similarity_matrix = slices @ slices.transpose(1, 2)  # [batch_size, n, n]

    n = slices.shape[1]
    return _off_diagonal_sum(similarity_matrix) / max(n * (n - 1), 1)


def kl_divergence(tensor, dim, reduction = 'mean'):
    """
    Calculates the pairwise KL divergence across a dimension. Each slice along dim
    is turned into a probability distribution with a softmax over its values.

    Args:
        tensor: A tensor of shape [batch_size, ...], such as [batch_size, channels, height, width].
        dim: The dimension to calculate the divergence across.
        reduction (str, optional): How to combine the pairs of slices:
            'mean' | 'sum'. Default: 'mean'.

    Returns:
        A scalar tensor, averaged over the batch. 0 means that all slices are identical,
        and larger values mean that they differ more.
    """
    if reduction not in ('mean', 'sum'):
        raise ValueError("Invalid reduction method. Choose 'mean' or 'sum'.")

    log_p = F.log_softmax(_flatten_across(tensor, dim), dim = -1)  # [batch_size, n, rest]
    p = log_p.exp()

    # KL(i || j) = sum(p_i * log p_i) - sum(p_i * log p_j)
    cross = p @ log_p.transpose(1, 2)  # [batch_size, n, n]
    own = torch.diagonal(cross, dim1 = 1, dim2 = 2).unsqueeze(2)
    kl_matrix = (own - cross).clamp(min = 0)

    total = _off_diagonal_sum(kl_matrix)
    if reduction == 'mean':
        n = kl_matrix.shape[1]
        total = total / max(n * (n - 1), 1)

    return total.mean()

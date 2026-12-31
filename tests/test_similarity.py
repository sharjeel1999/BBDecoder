import pytest
import torch
import torch.nn.functional as F

from BBDecoder import cosine_similarity, kl_divergence


def pairs(tensor, dim):
    """Every ordered pair of different slices along dim, for each batch item."""
    for item in tensor.unbind(0):
        slices = [s.flatten() for s in item.unbind(dim - 1)]
        yield [(a, b) for i, a in enumerate(slices) for j, b in enumerate(slices) if i != j]


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_kl_matches_torch_distributions(dim):
    x = torch.randn(2, 3, 4, 5)
    expected = []
    for item in pairs(x, dim):
        expected += [torch.distributions.kl_divergence(
            torch.distributions.Categorical(logits = a),
            torch.distributions.Categorical(logits = b)) for a, b in item]
    assert torch.isclose(kl_divergence(x, dim), torch.stack(expected).mean(), atol = 1e-5)


@pytest.mark.parametrize("dim", [1, 2, 3, -1])
def test_cosine_matches_pairwise(dim):
    x = torch.randn(2, 3, 4, 5)
    expected = [torch.stack([F.cosine_similarity(a, b, dim = 0) for a, b in item]).mean()
                for item in pairs(x, dim % 4)]
    assert torch.allclose(cosine_similarity(x, dim), torch.stack(expected), atol = 1e-5)


def test_identical_channels():
    x = torch.randn(1, 1, 8, 8).repeat(1, 4, 1, 1)
    assert kl_divergence(x, 1).item() == pytest.approx(0, abs = 1e-5)
    assert cosine_similarity(x, 1).item() == pytest.approx(1, abs = 1e-5)


def test_identical_scores_lower_than_different():
    peaked = torch.zeros(1, 4, 8, 8)
    peaked[:, :, 0, 0] = 12
    assert kl_divergence(peaked, 1) < kl_divergence(torch.randn(1, 4, 8, 8), 1)


def test_sum_reduction_and_bad_arguments():
    x = torch.randn(2, 3, 4, 5)
    assert torch.isclose(kl_divergence(x, 1, 'sum'), kl_divergence(x, 1) * 6)
    with pytest.raises(ValueError):
        kl_divergence(x, 1, 'none')
    with pytest.raises(ValueError):
        cosine_similarity(x, 0)

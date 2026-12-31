import csv
import os

import numpy as np
import pytest
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from BBDecoder import Master_analyzer
from BBDecoder.utilities import load_matching_weights


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding = 1)
        self.bn = nn.BatchNorm2d(8)
        self.relu = nn.ReLU(inplace = True)
        self.block = nn.Sequential(nn.Conv2d(8, 8, 3, padding = 1), nn.ReLU())
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        x = self.block(self.relu(self.bn(self.conv(x))))
        return self.fc(x.mean((2, 3)))


CONV, BN, RELU, BLOCK, FC = range(5)


@pytest.fixture
def analyzer(tmp_path):
    torch.manual_seed(0)
    return Master_analyzer(SmallCNN(), str(tmp_path), (1, 3, 16, 16))


def images(n = 2, height = 16, width = 16):
    return torch.randn(n, 3, height, width)


def train_step(analyzer, layer_inds = (CONV, BN, BLOCK, FC)):
    loss = analyzer.forward_propagation(images()).pow(2).mean()
    analyzer.backward_propagation(loss, collect_grads = True, layer_inds = list(layer_inds))


# ----- Setup -----

@pytest.mark.parametrize("size", [(1, 3, 16, 16), [1, 3, 16, 16], (3, 16, 16), [3, 16, 16]])
def test_input_size_forms(tmp_path, capsys, size):
    analyzer = Master_analyzer(SmallCNN(), str(tmp_path), size)
    assert analyzer.input_size == (1, 3, 16, 16)
    assert "Computational complexity: None" not in capsys.readouterr().out


def test_without_input_size(tmp_path):
    model = nn.Sequential(nn.Embedding(10, 4), nn.Linear(4, 10))
    analyzer = Master_analyzer(model, str(tmp_path))
    assert analyzer.forward_propagation(torch.tensor([[1, 2]])).shape == (1, 2, 10)
    with pytest.raises(ValueError):
        analyzer.visualize_architecture()


def test_architecture_graph(analyzer, monkeypatch):
    import graphviz
    rendered = []
    # Drawing the image needs the Graphviz program, so only build the graph here
    monkeypatch.setattr(graphviz.Digraph, "render", lambda self, *a, **k: rendered.append(self.source))
    analyzer.visualize_architecture()
    assert "Conv2d" in rendered[0]


# ----- Training mode -----

def test_analysis_keeps_training_mode(tmp_path):
    model = SmallCNN()
    model.bn.eval()  # a layer frozen by the user must stay frozen
    analyzer = Master_analyzer(model, str(tmp_path), (3, 16, 16))
    x = images(1)

    def check():
        assert model.training and model.conv.main_layer.training
        assert not model.bn.main_layer.training

    check()
    analyzer.get_sim(x, [CONV], 1)
    check()
    analyzer.get_inter_features(x, CONV, str(tmp_path))
    check()
    analyzer.GradCAM_run(BLOCK, x)
    check()
    analyzer.forward_propagation(x, record_comps = True)
    check()


# ----- Similarity -----

def test_get_sim_stops_recording(analyzer):
    analyzer.get_sim(images(1), [CONV], 1)
    analyzer.forward_propagation(images())
    assert len(analyzer.model.conv.sim_scores) == 1


# ----- Gradients -----

@pytest.mark.parametrize("iterations", [1, 3])
def test_save_collected_grads(analyzer, tmp_path, iterations):
    for _ in range(iterations):
        train_step(analyzer)
    assert analyzer.l1_norm.shape == (iterations, 4)
    analyzer.save_collected_grads(ep = 0)
    assert os.path.exists(tmp_path / 'Gradient_saves' / 'Epoch_0_Grad_graph.jpg')
    assert len(os.listdir(tmp_path / 'Gradient_saves' / 'norms')) == 4


@pytest.mark.parametrize("y_max", [None, 0.02])
def test_gradient_axis(analyzer, monkeypatch, y_max):
    train_step(analyzer)
    analyzer.max_grads = np.array([[0.001, 0.5, 3.0, 0.1]])
    tops = []
    original = plt.savefig
    monkeypatch.setattr(plt, "savefig", lambda *a, **k: (tops.append(plt.ylim()[1]), original(*a, **k)))
    analyzer.save_collected_grads(ep = 0, y_max = y_max)
    assert tops[0] == y_max if y_max else tops[0] >= 3.0


def test_unused_parameters_count_as_zero(analyzer):
    analyzer.model.fc.main_layer.weight.grad = None
    analyzer.collect_grads([FC])
    assert analyzer.max_grads.tolist() == [[0]]


def test_save_tracked_data(analyzer, tmp_path):
    train_step(analyzer)
    train_step(analyzer)
    analyzer.save_tracked_data(str(tmp_path / 'new'))
    with open(tmp_path / 'new' / 'tracked_grads.csv') as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    assert float(rows[0]['L1']) == pytest.approx(analyzer.l1_norm[0][0])


# ----- Weights -----

def test_pruned_layer_keeps_training(analyzer):
    optimizer = torch.optim.SGD(analyzer.parameters(), lr = 1.0)
    analyzer.threshold_pruning(0.1)
    weight = analyzer.model.conv.main_layer.weight
    assert ((weight == 0) | (weight.abs() > 0.1)).all() and (weight == 0).any()

    before = weight.detach().clone()
    train_step(analyzer)
    optimizer.step()
    assert not torch.equal(before, analyzer.model.conv.main_layer.weight)


def test_pruning_selected_layers(analyzer):
    before = analyzer.model.fc.main_layer.weight.detach().clone()
    analyzer.threshold_pruning(10, layer_inds = [CONV])
    assert (analyzer.model.conv.main_layer.weight == 0).all()
    assert torch.equal(before, analyzer.model.fc.main_layer.weight)


def test_weight_hist(analyzer, tmp_path):
    folder = tmp_path / 'not' / 'there'
    analyzer.visualize_weight_hist([CONV, RELU, BLOCK], str(folder))
    assert sorted(os.listdir(folder)) == ['hist_block.0.weight.jpg', 'hist_conv.jpg']


def test_weight_hist_of_custom_block(tmp_path):
    analyzer = Master_analyzer(nn.Sequential(SmallCNN()), str(tmp_path))
    analyzer.visualize_weight_hist([0])
    assert len(os.listdir(tmp_path / 'Weight_histograms')) == 4


def test_load_matching_weights():
    source, target = SmallCNN(), SmallCNN()
    weights = source.state_dict()
    weights['fc.weight'] = torch.zeros(1, 1)  # wrong shape, must be skipped
    fc = target.fc.weight.detach().clone()
    load_matching_weights(target, weights)
    assert torch.equal(target.conv.weight, source.conv.weight)
    assert torch.equal(target.fc.weight, fc)


# ----- Features -----

def test_default_feature_image_and_video(analyzer, tmp_path):
    cv2 = pytest.importorskip("cv2")
    for _ in range(3):
        analyzer.get_inter_features(images(1, 32, 64), CONV, str(tmp_path / 'saves'))
    files = analyzer.model.conv.feats_archive.get_all_flows()
    assert cv2.imread(files[0]).shape == (32, 64, 3)

    analyzer.compile_feature_evolution(CONV)
    video = cv2.VideoCapture(str(tmp_path / 'Layer0_feature_evolution.mp4'))
    frames = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(frame.shape)
    assert frames == [(32, 64, 3)] * 3


def test_features_that_are_not_images(analyzer, tmp_path):
    for _ in range(2):
        with pytest.warns(UserWarning, match = "numpy array"):
            analyzer.get_inter_features(images(1), FC, str(tmp_path))
    assert sorted(os.listdir(tmp_path / '4_fc')) == ['fc_0.npy', 'fc_1.npy']


# ----- Complexity -----

def test_comps(analyzer, tmp_path):
    mean_before = analyzer.model.bn.main_layer.running_mean.clone()
    analyzer.eval()
    analyzer.forward_propagation(images(1), record_comps = True)
    analyzer.train()
    assert torch.equal(mean_before, analyzer.model.bn.main_layer.running_mean)

    comps = analyzer.model.conv.comp_archive.get_comps()
    assert comps['flops'] == 3 * 8 * 3 * 3 * 16 * 16
    assert comps['inf_time'] > 0
    assert not analyzer.model.conv.record_comps
    analyzer.save_comps_plots(str(tmp_path / 'plots'))
    assert os.path.exists(tmp_path / 'plots' / 'comps_plots.png')


def test_comps_update_batch_norm_only_once(analyzer):
    analyzer.forward_propagation(images(), record_comps = True)
    assert analyzer.model.bn.main_layer.num_batches_tracked == 1


# ----- Grad-CAM -----

@pytest.mark.parametrize("layer", [CONV, BN, BLOCK])
def test_gradcam(analyzer, layer):
    x = images(2)
    heatmap = analyzer.GradCAM_run(layer, x, target_class = 1)

    # The same calculation, step by step
    m = analyzer.model.eval()
    h = x
    for i, module in enumerate([m.conv, m.bn, nn.ReLU(), m.block]):
        h = module(h)
        if i == {CONV: 0, BN: 1, BLOCK: 3}[layer]:
            activations = h
            activations.retain_grad()
    m.fc(h.mean((2, 3)))[:, 1].mean().backward()
    expected = torch.relu((activations.grad.mean((2, 3), keepdim = True) * activations).sum(1)).detach()
    expected = (expected - expected.min()) / (expected.max() - expected.min())
    np.testing.assert_allclose(heatmap, expected.numpy(), atol = 1e-5)


def test_gradcam_leaves_no_trace(analyzer):
    train_step(analyzer)
    grads = [p.grad.clone() for p in analyzer.parameters()]
    for _ in range(3):
        analyzer.GradCAM_run(BLOCK, images(1))
    assert all(torch.equal(a, p.grad) for a, p in zip(grads, analyzer.parameters()))
    assert len(analyzer.model.block.main_layer._forward_hooks) == 0


def test_gradcam_works_on_frozen_model(analyzer):
    analyzer.requires_grad_(False)
    assert analyzer.GradCAM_run(CONV, images(1)).shape == (1, 16, 16)


def test_gradcam_needs_feature_maps(analyzer):
    with pytest.raises(ValueError, match = "needs a layer"):
        analyzer.GradCAM_run(FC, images(1))

import torch.nn as nn

import os
import warnings
import matplotlib.pyplot as plt
import numpy as np

from ..utilities import cosine_similarity, kl_divergence, first_tensor
from ..archives import FlowArchive, GradArchive, CompArchive


def has_trainable_parameters(module):
    return any(p.requires_grad for p in module.parameters())


class Main_wrapper:
    """
    Watches one layer of a model and stores what is recorded from it.

    The layer stays where it is in the model. Recording uses PyTorch forward hooks,
    which are removed as soon as the recording is done.
    """
    def __init__(self, layer: nn.Module, name, index = None):
        self.main_layer = layer
        self.name = name    # full name in the model, such as 'layer3.0.conv2'
        self.index = index  # only for the top-level layers

        self.sim_scores = []

        self.inter_features_path = None
        # self.record_dim = None
        self.f_width, self.f_height = None, None
        self.post_proc_function = None
        self.feature_hook = None
        self.features = None

        self.feats_archive = FlowArchive()
        self.grad_archive = GradArchive()
        self.comp_archive = CompArchive()

    @property
    def Trainable(self):
        return has_trainable_parameters(self.main_layer)

    @property
    def label(self):
        """Name used for folders, such as '0_conv1' or 'layer3.0.conv2'."""
        return self.name if self.index is None else f'{self.index}_{self.name}'

    def initiate_hooks(self):
        """Records the activations for Grad-CAM until the returned hook is removed."""
        self.grad_archive.activations = None
        return self.main_layer.register_forward_hook(self.grad_archive._hook_activations)

    def record_similarity(self, sim_method, dim):
        """Scores each output of the layer until the returned hook is removed."""
        def hook(module, inputs, output):
            self.inter_channel_div(first_tensor(output), sim_method, dim)

        return self.main_layer.register_forward_hook(hook)

    def record_features(self, path = None, post_proc = None):
        """Keeps the next output of the layer, and saves it if there is a path. Then stops recording."""
        self.inter_features_path = path
        if post_proc is not None:
            self.post_proc_function = post_proc

        def hook(module, inputs, output):
            self.stop_feature_recording()
            features = first_tensor(output).detach().clone()
            self.features = features.cpu()
            if path is not None:
                self.save_recorded_features(features)

        self.stop_feature_recording()
        self.feature_hook = self.main_layer.register_forward_hook(hook)

    def stop_feature_recording(self):
        if self.feature_hook is not None:
            self.feature_hook.remove()
            self.feature_hook = None

    def default_processor(self, x):
        # Average the channels of a [1, channels, height, width] feature into one image
        x = x[0].detach().cpu()
        if x.dim() == 3:
            x = x.float().mean(dim = 0)
        return x.numpy()

    def get_frame_size(self):
        if self.f_width is None or self.f_height is None:
            raise ValueError("Feature dimensions are not set. Ensure to save features before getting frame size.")
        return self.f_width, self.f_height

    def save_recorded_features(self, feats):
        
        layer_path = os.path.join(self.inter_features_path, self.label)
        if not os.path.exists(layer_path):
            os.makedirs(layer_path)
        
        assert feats.shape[0] == 1, "Batch size must be 1 for feature saving."
        post_proc = self.post_proc_function or self.default_processor
        if not callable(post_proc):
            raise TypeError(f"post_proc_function must be callable, but got type: {type(post_proc)}")

        feats = post_proc(feats)
        if not isinstance(feats, np.ndarray):
            raise TypeError(f"output of the post_proc function must be a numpy array, but got type: {type(feats)}")

        file_path = os.path.join(layer_path, f'{self.name}_{self.feats_archive.max_index}')
        is_image = feats.ndim == 2 or (feats.ndim == 3 and feats.shape[2] in (3, 4))
        if is_image:
            file_path += '.png'
            plt.imsave(file_path, feats)#, cmap='gray')
            if self.f_width is None:
                self.f_height, self.f_width = feats.shape[:2]
        else:
            file_path += '.npy'
            np.save(file_path, feats)
            warnings.warn(f"Features of shape {feats.shape} are not an image. Saved as a numpy array, "
                          "which can't be used in the feature video.")
        self.feats_archive.add_flow(file_path)


    def inter_channel_div(self, x, sim_method, dim):
        if sim_method == 'cosine':
            sim = cosine_similarity(x, dim)
        elif sim_method == 'kl_divergence':
            sim = kl_divergence(x, dim)
        else:
            raise ValueError("Invalid similarity method. Choose 'cosine' or 'kl_divergence'.")
        self.sim_scores.append(sim)

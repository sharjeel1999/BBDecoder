import torch
import torch.nn as nn
import numpy as np

import matplotlib.pyplot as plt
import os
from pathlib import Path

from ..archives import Result
from ..visualizer import plot_weight_hist, save_figure

class LayerAnalyzer():
    def __init__(self):
        pass

    def get_weight_hist(self, layer_inds, bins = 50):
        """
        Returns the histogram of each weight in the layers, with one row for each bin.

        Args:
            layer_inds: Layers to be processed, by index or name.
            bins: Number of bins.
        """
        rows = []
        for layer in self.get_layers(layer_inds):
            if layer.Trainable:
                if isinstance(getattr(layer.main_layer, 'weight', None), torch.Tensor):
                    rows += self._weight_hist_rows(layer.main_layer.weight, layer.name, bins)
                else:
                    # A block of several layers: one histogram for each weight inside it
                    for sub_name, param in layer.main_layer.named_parameters():
                        if "weight" in sub_name:
                            rows += self._weight_hist_rows(param, f'{layer.name}.{sub_name}', bins)
        return Result('weight_hist', rows)

    def _weight_hist_rows(self, weight, name, bins):
        counts, edges = np.histogram(weight.detach().float().cpu().numpy(), bins = bins)
        return [{'layer': name, 'bin_start': start, 'bin_end': end, 'count': count}
                for start, end, count in zip(edges[:-1], edges[1:], counts)]

    def visualize_weight_hist(self, layer_inds, save_folder = None, bins = 50):
        """
        Saves a histogram of each weight in the layers. Returns the data, as in get_weight_hist().
        """
        if save_folder is None:
            save_folder = os.path.join(self.save_path, 'Weight_histograms')

        result = self.get_weight_hist(layer_inds, bins)
        for layer in result.layers:
            save_figure(plot_weight_hist(result, layer), os.path.join(save_folder, f'hist_{layer}.jpg'))
        return result

    def threshold_pruning(self, threshold, layer_inds = None):
        """
        Sets weights with a magnitude up to threshold to zero. Weights are changed in place,
        so the optimizer keeps training them and they can become non-zero again.

        Args:
            threshold: Largest magnitude to remove.
            layer_inds (optional): Layers to prune. Only a layer's own weight is pruned, so
                select the layers inside a block by name. Default: the layers whose gradients
                were collected last, or every top-level layer if none were.
        """
        if layer_inds is None:
            layer_inds = self.layer_inds

        for layer in self.get_layers(layer_inds):
            weight = getattr(layer.main_layer, 'weight', None)
            if isinstance(weight, torch.Tensor):
                with torch.no_grad():
                    weight.mul_(weight.abs() > threshold)


def test_function_graph(function, function_name, input_shape, y_output, itter_dim = 0):
    diff = len(input_shape) - itter_dim

    x_data = torch.linspace(-3, 3, input_shape[itter_dim + 1] * input_shape[itter_dim + 2], device=y_output.get_device()).view(1, 1, 197, 64)
    x_data = x_data.repeat(1, y_output.shape[1], 1, 1)
    
    y_output = function(x_data)
    
    x_dataf = x_data.reshape(x_data.shape[0]*6, 197*64).detach().cpu().numpy()
    y_outputf = y_output.reshape(y_output.shape[0]*6, 197*64).detach().cpu().numpy()
    
    for i in range(6):
        x_data = x_dataf[i, :]
        y_output = y_outputf[i, :]
        label_size = 24
        legend_size = 18
        plt.figure(figsize=(10, 6))
        plt.plot(x_data, y_output, 'r-', label=f'{function_name} Function', linewidth=4)

        # Add details for better readability and presentation
        # plt.title(f'Fitting Complex Function to {function_name}', fontsize=16)
        plt.xlabel('x', fontsize=label_size)
        plt.ylabel('y', fontsize=label_size)
        plt.legend(fontsize=label_size)
        plt.grid(True)  # Turn on grid
        plt.tight_layout()  # Adjust layout to not cut off elements
    
        # Increase tick font size
        plt.xticks(fontsize=legend_size)
        plt.yticks(fontsize=legend_size)
    
        #plt.show()
        i = 0
        my_file = Path(f'/home/user/sharjeel/DEIT/saves/activation_saves/sin_rational/{function_name}_{str(i)}_fit.png')
        while my_file.is_file():
            print('=== ', i, ' ===')
            i += 1
            my_file = Path(f'/home/user/sharjeel/DEIT/saves/activation_saves/sin_rational/{function_name}_{str(i)}_fit.png')
            
        plt.savefig(f'/home/user/sharjeel/DEIT/saves/activation_saves/sin_rational/{function_name}_{str(i)}_fit.png')


def check_feature_hist(input_feats, save_path, bins = 50, min = 0, max = 1):
    bins = 50
    x = range(bins)

    hist_after = torch.histc(input_feats, bins=bins, min=min, max=max, out=None)
    plt.bar(x, hist_after.detach().cpu().numpy())
    plt.savefig(save_path)
    plt.clf()


def save_feature_maps(x):
    import cv2  # optional dependency: pip install BBDecoder[video]

    print('===== attention shape: ', x.shape)
    visual_save_path = "/home/user/sharjeel/DEIT/saves/attention_saves/"
        
    image_name = 'head_0.png'
    cv2.imwrite(os.path.join(visual_save_path, image_name), x[0, 0, :, :].detach().cpu().numpy()*255)
    plt.imshow(x[0, 0, :, :].cpu().detach().numpy())
    plt.show()
    
    image_name = 'head_3.png'
    cv2.imwrite(os.path.join(visual_save_path, image_name), x[0, 3, :, :].detach().cpu().numpy()*255)
    
    image_name = 'head_4.png'
    cv2.imwrite(os.path.join(visual_save_path, image_name), x[0, 4, :, :].detach().cpu().numpy()*255)
    
    image_name = 'head_5.png'
    cv2.imwrite(os.path.join(visual_save_path, image_name), x[0, 5, :, :].detach().cpu().numpy()*255)
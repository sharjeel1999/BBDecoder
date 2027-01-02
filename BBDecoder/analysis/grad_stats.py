import os
import numpy as np
import matplotlib.pyplot as plt

import torch

from ..archives import Result
from ..visualizer import plot_gradient_flow, plot_gradient_norms, save_figure

class GradAnalyzer():
    def __init__(self):
        self.ave_grads = []
        self.max_grads = []
        self.l1_norm = []
        self.l2_norm = []
        self.layer_inds = []

    def collect_grads(self, layer_inds):
        self.layer_inds = layer_inds
        # OR maybe instead of using check_grads() function perform this for each layer using
        # grad_archive stored in each layer wrapper. CHECK WHICH IS MORE EFFICIENT!!!!!!!
        iter_ave, iter_max, l1_norm, l2_norm, rec_layers = self.check_grads()
        self.rec_layers = rec_layers
        if len(self.ave_grads) == 0:
            # One row per iteration
            self.ave_grads = iter_ave[None, :]
            self.max_grads = iter_max[None, :]
            self.l1_norm = l1_norm[None, :]
            self.l2_norm = l2_norm[None, :]
        else:
            self.ave_grads = np.vstack((self.ave_grads, iter_ave))
            self.max_grads = np.vstack((self.max_grads, iter_max))
            self.l1_norm = np.vstack((self.l1_norm, l1_norm))
            self.l2_norm = np.vstack((self.l2_norm, l2_norm))


    def get_collected_grads(self):
        """
        Returns the gradients collected so far, with one row for each parameter in each
        iteration: the mean and max of the absolute gradient, and its L1 and L2 norm.
        """
        if len(self.ave_grads) == 0:
            raise ValueError("No gradients collected. Call backward_propagation(loss, collect_grads = True, layer_inds = [...]) first.")

        rows = [{'iteration': i, 'layer': layer, 'mean': self.ave_grads[i][j], 'max': self.max_grads[i][j],
                 'l1': self.l1_norm[i][j], 'l2': self.l2_norm[i][j]}
                for i in range(len(self.ave_grads)) for j, layer in enumerate(self.rec_layers)]
        return Result('gradients', rows, values = ['mean', 'max', 'l1', 'l2'])


    def clear_collected_grads(self):
        self.ave_grads = []
        self.max_grads = []
        self.rec_layers = None
        self.l1_norm = []
        self.l2_norm = []


    def save_collected_grads(self, ep, save_folder = None, y_max = None):
        """
        Saves the gradient flow chart and the norm of each parameter, then clears the collected data.

        Args:
            ep: Epoch number, used in the file names.
            save_folder (optional): Folder for the charts. Default: 'Gradient_saves' in save_path.
            y_max (optional): Top of the gradient axis, to zoom in on small gradients.
                By default the axis fits the largest gradient.

        Returns:
            The collected data, as in get_collected_grads().
        """
        result = self.get_collected_grads()

        if save_folder is None:
            save_folder = os.path.join(self.save_path, 'Gradient_saves')

        save_figure(plot_gradient_flow(result, y_max), os.path.join(save_folder, f'Epoch_{ep}_Grad_graph.jpg'))
        for layer in result.layers:
            save_figure(plot_gradient_norms(result, layer), os.path.join(save_folder, 'norms', f'Epoch_{ep}_{layer}.jpg'))

        self.clear_collected_grads()
        return result


    def generate_hist(self, p, index):
        if p.grad is not None:
            gradients = p.grad.cpu().numpy().flatten()
            plt.figure()
            plt.hist(gradients, bins = 50)
            plt.title(f"Gradient Histogram - {index}")
            plt.xlabel("Gradient Value")
            plt.ylabel("Frequency")
            plt.grid(True)

            save_path = os.path.join(self.save_folder, f"histograms/grad_hist_{index}.jpg")
            plt.savefig(save_path)
            plt.close()  # Close the plot to prevent overlapping
        else:
            print(f"No gradients available for layer: {index}")

    def check_grads(self):
        ave_grads = []
        max_grads = []
        l1_grads = []
        l2_grads = []
        layers = []
        seen = set()
        for layer in self.get_layers(self.layer_inds):
            for n, p in layer.main_layer.named_parameters():
                # A parameter can be selected twice, such as with ['layer1', 'layer1.0']
                if(p.requires_grad) and ("bias" not in n) and (p not in seen):
                    seen.add(p)
                    layers.append(f'{layer.name}.{n}')
                    if p.grad is None:
                        ave_grads.append(0)
                        max_grads.append(0)
                        l1_grads.append(0)
                        l2_grads.append(0)
                    else:
                        ave_grads.append(p.grad.abs().mean().item())
                        max_grads.append(p.grad.abs().max().item())
                        l1_grads.append(p.grad.abs().sum().item())
                        l2_grads.append(torch.sqrt((p.grad**2).sum()).item())
                    # if self.grad_hist_flag:
                    #     self.generate_hist(p, layer.index)

        return np.array(ave_grads), np.array(max_grads), np.array(l1_grads), np.array(l2_grads), np.array(layers)



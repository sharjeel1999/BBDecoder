import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import torch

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


    def save_collected_grads(self, ep, save_folder = None, y_max = None):
        """
        Saves the gradient flow chart and the norm of each parameter, then clears the collected data.

        Args:
            ep: Epoch number, used in the file names.
            save_folder (optional): Folder for the charts. Default: 'Gradient_saves' in save_path.
            y_max (optional): Top of the gradient axis, to zoom in on small gradients.
                By default the axis fits the largest gradient.
        """
        if len(self.ave_grads) == 0:
            raise ValueError("No gradients collected. Call backward_propagation(loss, collect_grads = True, layer_inds = [...]) first.")

        # Max of the Max grads !! or mean of max grads??
        max_grads = np.max(self.max_grads, axis = 0)
        ave_grads = np.mean(self.ave_grads, axis = 0)

        plt.figure(figsize=(15, 6)) # (width, height)

        plt.bar(np.arange(len(max_grads)), max_grads, alpha=0.1, lw=1, color="c")
        plt.bar(np.arange(len(max_grads)), ave_grads, alpha=0.1, lw=1, color="b")
        plt.hlines(0, -0.5, len(ave_grads)-0.5, lw=2, color="k" )
        plt.xticks(range(0,len(ave_grads), 1), self.rec_layers, rotation="vertical")
        plt.xlim(left=-0.5, right=len(ave_grads)-0.5)
        top = y_max if y_max is not None else max_grads.max() * 1.05
        if np.isfinite(top) and top > 0:
            plt.ylim(bottom = -0.05 * top, top = top)
        plt.xlabel("Layers")
        plt.ylabel("average gradient")
        plt.title("Gradient flow")
        plt.grid(True)
        plt.legend([Line2D([0], [0], color="c", lw=4),
                    Line2D([0], [0], color="b", lw=4),
                    Line2D([0], [0], color="k", lw=4)], ['max-gradient', 'mean-gradient', 'zero-gradient'])
        plt.tight_layout()

        if save_folder == None:
            save_folder = os.path.join(self.save_path, 'Gradient_saves')
            
        save_path = os.path.join(save_folder, f'Epoch_{ep}_Grad_graph.jpg')
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        plt.savefig(save_path)
        plt.close()

        self.plot_paired_lines_from_arrays(save_folder, ep)

        self.ave_grads = []
        self.max_grads = []
        self.rec_layers = None
        self.l1_norm = []
        self.l2_norm = []


    def plot_paired_lines_from_arrays(self, save_dir, ep):
        
        norm_save_path = os.path.join(save_dir, 'norms')
        if not os.path.exists(norm_save_path):
            os.makedirs(norm_save_path)

        a, b = self.l1_norm.shape  # Get the dimensions (both arrays have the same shape)

        for i in range(b):
            plt.figure(figsize=(10, 6))  # Create a new figure for each pair of lines
            plt.title(f"Gradient norm (Layer {self.rec_layers[i]})")  # Unique title for each subplot
            plt.xlabel('Iterations')
            plt.ylabel("Gradient Norm")

            # Plot the two lines on the same graph
            plt.plot(self.l1_norm[:, i], label=f'L1', color='blue')
            plt.plot(self.l2_norm[:, i], label=f'L2', color='orange')

            plt.legend()
            plt.grid(True)
            
            save_path = os.path.join(norm_save_path, f'Epoch_{ep}_{self.rec_layers[i]}.jpg')
            plt.savefig(save_path)
            plt.close()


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



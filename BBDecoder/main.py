from .visualizer import list_layers, draw_graph
from .analysis import GradAnalyzer, LayerAnalyzer
from .wrappers import Main_wrapper
from .utilities import evaluation_mode, batched_input_size

import torch
import torch.nn as nn
import csv
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from ptflops import get_model_complexity_info

class Master_analyzer(nn.Module, GradAnalyzer, LayerAnalyzer):
    def __init__(self,
                 model,
                 save_path,
                 input_size = None,
                 depth = 3,
                 modular = True
                 ):
        """
        Wrappes the entire model and contains functions to visualize and analyze the wrapped model
        Args:
            model: Model to be analyzed.
            save_path: Main folder where the analysis results are saved.
            input_size (optional): Input size of the model, such as (1, 3, 32, 32) or (3, 32, 32).
                Sizes with four or more dimensions must include the batch dimension.
                Leave it out for models that don't take a single float tensor, such as
                language models. The complexity summary is then skipped.
        """
        super(Master_analyzer, self).__init__()
        self.model = model
        self.input_size = None if input_size is None else batched_input_size(input_size)
        self.save_path = save_path
        self.modular = modular
        self.depth = depth

        self.layer_inds = None
        self.vid_out = None

        self.ave_grads = []
        self.max_grads = []
        self.l1_norm = []
        self.l2_norm = []

        self.layer_names = []

        self.cur_depth = 0
        self.wrap_layers()

        self.summary()
        # self.visualize_architecture()

        # I need to be able to access things like:
        # 1) list of all indices and names of layers

    def summary(self):
        print('----- List of layer and their indices -----')
        list_layers(self.model)

        # total_params = sum(p.numel() for p in self.model.parameters())
        # print(f'----- Total model parameters: {total_params} -----')

        if self.input_size is None:
            print(f'Number of parameters: {sum(p.numel() for p in self.model.parameters())}')
            print('Pass input_size to also get the computational complexity.')
            return

        # ptflops adds the batch dimension itself, and leaves the model in evaluation mode
        with evaluation_mode(self.model):
            macs, params = get_model_complexity_info(self.model, self.input_size[1:], as_strings=True,
                                            print_per_layer_stat=True, verbose=True, ost=sys.stdout)

        print(f'Computational complexity: {macs}')
        print(f'Number of parameters: {params}')


    def visualize_architecture(self):
        if self.input_size is None:
            raise ValueError("Pass input_size to Master_analyzer to draw the architecture.")

        param = next(self.model.parameters(), None)
        device = param.device if param is not None else 'cpu'
        with evaluation_mode(self):
            model_graph = draw_graph(self, input_size = self.input_size, expand_nested=True, hide_module_functions=True,
                                     directory = self.save_path, depth = 5, device = device)
        model_graph.visual_graph.render("Model_architecture", format = "png")
        print('-------- Model architecture saved -----')

    def intiate_comps_recording(self):
        for name, module in self.model.named_children():
                if isinstance(module, Main_wrapper):
                    module.record_comps = True

    def stop_comps_recording(self):
        for name, module in self.model.named_children():
            if isinstance(module, Main_wrapper):
                module.record_comps = False

    # since i am not using torchview maybe remove this and just use forward_propagation or replace it with forward_propagation
    # CHECK THIS........
    def forward(self, x, *args, **kwargs):
        # this is just for torchview visualization
        return self.model(x, *args, **kwargs)


    def wrap_layers(self):
            for z, (name, module) in enumerate(self.model.named_children()):
                self.layer_names.append(name)
                
                if isinstance(module, nn.Module) or isinstance(module, nn.Sequential):#and not list(module.children()):  
                    setattr(self.model, name, Main_wrapper(module, name, z))


    def forward_propagation(self, x, record_comps=False, *args, **kwargs):
        if record_comps:
            self.intiate_comps_recording()

        try:
            return self.model(x, *args, **kwargs)
        finally:
            if record_comps:
                self.stop_comps_recording()


    def backward_propagation(self, loss, collect_grads = False, layer_inds = None):
        """
        Calculates gradients and stores for specified layers.

        Args:
            loss: loss between prediction and ground truth.
            collect_grad: Beggins to collect gradients, L1 and L2 norms if collect_grad = True.
            layers: List of layers to be processed.
        """
        loss.backward()

        if layer_inds is not None:
            if collect_grads:
                self.collect_grads(layer_inds)

    # should i create a CompAnalyzer class in analysis folder and move this function there? CHECK THIS.........
    def save_comps_plots(self, save_folder):
        #create 2 plt plots one for flops and one for inference time
        flops = []        
        inf_times = []
        layer_names = []
        for name, module in self.model.named_children():
            comps_info = module.comp_archive.get_comps()
            if comps_info['flops'] is not None and module.Trainable:
                flops.append(comps_info['flops'])
                inf_times.append(comps_info['inf_time'])
                layer_names.append(module.name)

        if len(layer_names) == 0:
            raise ValueError("Nothing recorded. Call forward_propagation(x, record_comps = True) first.")

        os.makedirs(save_folder, exist_ok = True)
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.bar(layer_names, flops)
        plt.title('MACs per Layer')
        plt.xlabel('Layer')
        plt.ylabel('MACs')
        plt.xticks(rotation=45)
        plt.grid(axis='y')
        
        plt.subplot(1, 2, 2)
        plt.bar(layer_names, inf_times)
        plt.title('Inference Time per Layer')
        plt.xlabel('Layer')
        plt.ylabel('Inference Time (seconds)')
        plt.xticks(rotation=45)
        plt.grid(axis='y')

        save_path = os.path.join(save_folder, 'comps_plots.png')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()


    # save_tracked_data() is no longer needed collect_grads() in GradAnalyzer does this.
    # CONFIRM AND DELETE LATER
    def save_tracked_data(self, save_folder):
        """
        Saves the collected L1 and L2 gradient norms as a csv file.
        Call it before save_collected_grads(), which clears the collected data.
        """
        if len(self.l1_norm) == 0:
            raise ValueError("No gradients collected. Call backward_propagation(loss, collect_grads = True, layer_inds = [...]) first.")

        os.makedirs(save_folder, exist_ok = True)
        save_path = os.path.join(save_folder, 'tracked_grads.csv')
        with open(save_path, 'w', newline = '') as file:
            writer = csv.writer(file)
            writer.writerow(['Iteration', 'Layer', 'L1', 'L2'])
            for i in range(len(self.l1_norm)):
                for j, layer in enumerate(self.rec_layers):
                    writer.writerow([i, layer, self.l1_norm[i][j], self.l2_norm[i][j]])


    # Runs a forward prop, so it must stay here
    def get_sim(self, x, layer_inds, dim, sim_method = 'kl_divergence'):
        """
        Calculates the similarity between the features across dim.

        Args:
            x: Input to the model.
            layer_inds: A list containing the layers that need to be processed.
            dim: Dimension to calculate the similarity across.
            sim_method (str, optional): Specifies the method to apply for similarity:
                'cosine' | 'kl_divergence'. Default: 'kl_divergence'.
                KL divergence is 0 for identical features and grows as they differ.
                Cosine similarity is 1 for identical features.
        """
        for name, module in self.model.named_children():
            if module.index in layer_inds:
                module.record_sim = True
                module.sim_method = sim_method
                module.sim_dim = dim

        try:
            with evaluation_mode(self.model), torch.no_grad():
                _ = self.model(x)
        finally:
            for name, module in self.model.named_children():
                module.record_sim = False

        for name, module in self.model.named_children():
            if module.index in layer_inds:
                print(f'Layer Index: {module.index}, Layer Name: {module.name}, Similarity Scores: {module.sim_scores}')
    


    def initiate_feature_recoding(self, layer, path, post_proc = None):
        """
        Initiates the recording of intermediate features for the specified layer.

        Args:
            layer: Layer to be processed.
        """
        for name, module in self.model.named_children():
            if module.index == layer:
                module.record_inter_features = True
                module.inter_features_path = path
                if post_proc is not None:
                    module.post_proc_function = post_proc
                    
                # if dim is not None:
                #     module.record_dim = dim
                break

    # Maybe do this for a batch of inputs instead of a single test_input
    def get_inter_features(self, test_input, layer, path, post_proc = None):
        """
        Saves the intermediate features of the specified layer.

        Args:
            test_input: Input tensor to be passed through the model.
            layer: Layer to be processed.
            path: Folder Path to save the intermediate features.
            post_proc (optional): Function that turns the features into a numpy image of shape
                [height, width] or [height, width, 3]. By default the channels are averaged.
        """

        self.initiate_feature_recoding(layer, path, post_proc)

        with evaluation_mode(self.model), torch.no_grad():
            _ = self.model(test_input)

    # initiate recording before calling this function. initiate recoding -> train -> compile_feature_evolution
    def compile_feature_evolution(self, layer, fps = 5):
        """
        Compiles the saved feature images of the specified layer into a video.
        Needs OpenCV: pip install BBDecoder[video]

        Args:
            layer: Layer to be processed.
            fps: Frames per second of the video.
        """
        try:
            import cv2
        except ImportError as e:
            raise ImportError("compile_feature_evolution needs OpenCV: pip install BBDecoder[video]") from e

        for name, module in self.model.named_children():
            if module.index == layer:
                frames = []
                for sample in module.feats_archive.get_all_flows():
                    image = cv2.imread(sample) if sample.endswith('.png') else None
                    if image is None:
                        print(f'Could not open image at path: {sample}')
                    else:
                        frames.append(image)

                if len(frames) == 0:
                    raise ValueError(f"No feature images saved for layer {layer}. Call get_inter_features() first.")

                os.makedirs(self.save_path, exist_ok = True)
                video_path = os.path.join(self.save_path, f'Layer{module.index}_feature_evolution.mp4')
                width, height = module.get_frame_size()
                vid_out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
                if not vid_out.isOpened():
                    raise RuntimeError(f'Could not open video writer for {video_path}')

                for image in frames:
                    # The writer silently drops frames of any other size
                    if image.shape[:2] != (height, width):
                        image = cv2.resize(image, (width, height))
                    vid_out.write(image)
                vid_out.release()
                return

        raise ValueError(f"Layer with index {layer} not found.")


    def GradCAM_run(self, layer, input_tensor, target_class = None):
        """
        Generates a Grad-CAM heatmap for the specified layer.

        Supports classification outputs shaped (N, C) and segmentation outputs
        shaped (N, C, H, W) by reducing the selected class scores to a scalar
        before backpropagation.
        """

        target_module = None
        for name, module in self.model.named_children():
            if module.index == layer:
                target_module = module
                break

        if target_module is None:
            raise ValueError(f"Layer with index {layer} not found.")

        hook = target_module.initiate_hooks()
        try:
            with evaluation_mode(self.model), torch.enable_grad():
                output = self.model(input_tensor)
        finally:
            hook.remove()

        if output.dim() == 4:  # Segmentation: (N, C, H, W)
            if target_class is None:
                target_class = torch.sum(output, dim=(2, 3)).argmax(dim=1)[0].item()
            target_score = output[:, target_class, :, :].mean()

        elif output.dim() == 2:  # Classification: (N, C)
            if target_class is None:
                target_class = output.argmax(dim=1)[0].item()
            target_score = output[:, target_class].mean()

        else:
            raise ValueError(f"Unsupported output shape {tuple(output.shape)} for Grad-CAM.")

        # Leaves the .grad of the model's parameters untouched
        target_module.grad_archive.record_gradients(target_score)

        return target_module.grad_archive.get_local_heatmap()

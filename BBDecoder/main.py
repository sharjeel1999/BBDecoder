from .visualizer import list_layers, draw_graph, plot_comps, save_figure
from .analysis import GradAnalyzer, LayerAnalyzer
from .wrappers import Main_wrapper
from .utilities import evaluation_mode, batched_input_size, first_tensor
from .archives import Result

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode
import difflib
import os
import sys
import numpy as np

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
        Contains functions to visualize and analyze a model. The model itself is not changed:
        its layers are recorded with hooks, which are removed after each analysis.

        Layers are selected by index or by name. Top-level layers have an index (0, 1, ...).
        Every layer has a name, such as 'layer3.0.conv2'. Both are printed at the start.

        Args:
            model: Model to be analyzed.
            save_path: Main folder where the analysis results are saved.
            input_size (optional): Input size of the model, such as (1, 3, 32, 32) or (3, 32, 32).
                Sizes with four or more dimensions must include the batch dimension.
                Leave it out for models that don't take a single float tensor, such as
                language models. The complexity summary is then skipped.
            depth: How many levels of nested layers to show in the layer list and the
                architecture graph. Deeper layers can still be selected by name.
            modular: Not used.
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

        self.layers = {}
        self.wrap_layers()

        self.summary()
        # self.visualize_architecture()

        # I need to be able to access things like:
        # 1) list of all indices and names of layers

    def summary(self):
        print('----- List of layer and their indices -----')
        list_layers(self.model, self.depth)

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
                                     directory = self.save_path, depth = self.depth + 1, device = device)
        model_graph.visual_graph.render("Model_architecture", format = "png")
        print('-------- Model architecture saved -----')

    # since i am not using torchview maybe remove this and just use forward_propagation or replace it with forward_propagation
    # CHECK THIS........
    def forward(self, x, *args, **kwargs):
        # this is just for torchview visualization
        return self.model(x, *args, **kwargs)


    def wrap_layers(self):
        """Creates a recorder for each top-level layer. The model is not changed."""
        for z, (name, module) in enumerate(self.model.named_children()):
            self.layer_names.append(name)
            self.layers[name] = Main_wrapper(module, name, z)


    def get_layer(self, layer):
        """
        Returns the recorder of a layer.

        Args:
            layer: Index of a top-level layer, or the name of any layer, such as 'layer3.0.conv2'.
        """
        if isinstance(layer, (int, np.integer)):
            if not 0 <= layer < len(self.layer_names):
                raise ValueError(f"Layer with index {layer} not found. The model has indices 0 to {len(self.layer_names) - 1}.")
            layer = self.layer_names[layer]

        modules = dict(self.model.named_modules(remove_duplicate = False))
        if not layer or layer not in modules:
            close = difflib.get_close_matches(str(layer), modules, n = 3)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise ValueError(f"Layer with name '{layer}' not found.{hint}")

        if layer not in self.layers:
            self.layers[layer] = Main_wrapper(modules[layer], layer)
        # The layer may have been replaced in the model, such as a new classifier head
        self.layers[layer].main_layer = modules[layer]
        return self.layers[layer]


    def get_layers(self, layer_inds = None):
        """Returns the recorders of one or several layers. Default: every top-level layer."""
        if layer_inds is None:
            layer_inds = self.layer_names
        elif isinstance(layer_inds, (str, int, np.integer)):
            layer_inds = [layer_inds]
        return list(dict.fromkeys(self.get_layer(layer) for layer in layer_inds))


    def forward_propagation(self, x, record_comps=False, *args, comp_layers=None, **kwargs):
        """
        Runs the model on x. Other arguments are passed on to the model.

        Args:
            x: Input to the model.
            record_comps: Measures the operations and inference time of the layers, for
                save_comps_plots(). This runs the model two more times, in evaluation mode.
            comp_layers (optional): Layers to measure. Default: every top-level layer.
        """
        if record_comps:
            self.record_comps(x, *args, comp_layers = comp_layers, **kwargs)

        return self.model(x, *args, **kwargs)


    def record_comps(self, x, *args, comp_layers=None, **kwargs):
        layers = self.get_layers(comp_layers)
        for layer in self.layers.values():
            layer.comp_archive.reset()

        counter = FlopCounterMode(display = False)
        hooks = []
        try:
            with evaluation_mode(self.model), torch.no_grad():
                # Counting slows the model down, so time it in a separate pass
                for layer in layers:
                    hooks += layer.comp_archive.record_comps(layer.main_layer, counter)
                with counter:
                    self.model(x, *args, **kwargs)
                self._remove_hooks(hooks)

                for layer in layers:
                    hooks += layer.comp_archive.record_inf_time(layer.main_layer)
                self.model(x, *args, **kwargs)
        finally:
            self._remove_hooks(hooks)


    def _remove_hooks(self, hooks):
        while hooks:
            hooks.pop().remove()


    def _did_not_run(self, layer):
        return RuntimeError(f"Layer '{layer.name}' did not run in the forward pass, so nothing was recorded. "
                            "Its parent may use the weights directly or skip it. Select the parent layer instead.")


    def backward_propagation(self, loss, collect_grads = False, layer_inds = None):
        """
        Calculates gradients and stores for specified layers.

        Args:
            loss: loss between prediction and ground truth.
            collect_grad: Beggins to collect gradients, L1 and L2 norms if collect_grad = True.
            layer_inds: List of layers to be processed, by index or name.
        """
        loss.backward()

        if layer_inds is not None:
            if collect_grads:
                self.collect_grads(layer_inds)

    # should i create a CompAnalyzer class in analysis folder and move this function there? CHECK THIS.........
    def get_comps(self):
        """
        Returns the multiply-accumulate operations and inference time (in seconds) of the
        layers measured by forward_propagation(x, record_comps = True), one row per layer.
        """
        rows = []
        for layer in self.layers.values():
            comps_info = layer.comp_archive.get_comps()
            if comps_info['flops'] is not None:
                rows.append({'layer': layer.name, 'macs': comps_info['flops'], 'inf_time': comps_info['inf_time'],
                             'trainable': layer.Trainable})

        if len(rows) == 0:
            raise ValueError("Nothing recorded. Call forward_propagation(x, record_comps = True) first.")
        return Result('comps', rows, values = ['macs', 'inf_time'])


    def save_comps_plots(self, save_folder):
        """Saves a chart of the trainable layers. Returns the data of all layers, as in get_comps()."""
        result = self.get_comps()
        trainable = Result(result.kind, [row for row in result if row['trainable']], result.values)
        if len(trainable) == 0:
            raise ValueError("None of the measured layers has trainable parameters. Use plot_comps(get_comps()) to draw them.")
        save_figure(plot_comps(trainable), os.path.join(save_folder, 'comps_plots.png'))
        return result


    # save_tracked_data() is no longer needed collect_grads() in GradAnalyzer does this.
    # CONFIRM AND DELETE LATER
    def save_tracked_data(self, save_folder):
        """
        Saves the collected L1 and L2 gradient norms as a csv file.
        Call it before save_collected_grads(), which clears the collected data.
        """
        result = self.get_collected_grads()
        rows = [{'Iteration': row['iteration'], 'Layer': row['layer'], 'L1': row['l1'], 'L2': row['l2']} for row in result]
        Result(result.kind, rows).to_csv(os.path.join(save_folder, 'tracked_grads.csv'))
        return result


    # Runs a forward prop, so it must stay here
    def get_sim(self, x, layer_inds, dim, sim_method = 'kl_divergence', **model_kwargs):
        """
        Calculates the similarity between the features across dim.

        Args:
            x: Input to the model.
            layer_inds: A list containing the layers that need to be processed, by index or name.
            dim: Dimension to calculate the similarity across.
            sim_method (str, optional): Specifies the method to apply for similarity:
                'cosine' | 'kl_divergence'. Default: 'kl_divergence'.
                KL divergence is 0 for identical features and grows as they differ.
                Cosine similarity is 1 for identical features.
            model_kwargs: Other arguments for the model, such as attention_mask.

        Returns:
            A result with one row per layer and its 'score', averaged over the batch.
        """
        layers = self.get_layers(layer_inds)
        counts = [len(layer.sim_scores) for layer in layers]
        hooks = []
        try:
            for layer in layers:
                hooks.append(layer.record_similarity(sim_method, dim))
            with evaluation_mode(self.model), torch.no_grad():
                _ = self.model(x, **model_kwargs)
        finally:
            self._remove_hooks(hooks)

        rows = []
        for layer, count in zip(layers, counts):
            if len(layer.sim_scores) == count:
                raise self._did_not_run(layer)
            index = '' if layer.index is None else f'Layer Index: {layer.index}, '
            print(f'{index}Layer Name: {layer.name}, Similarity Scores: {layer.sim_scores}')
            scores = [score.mean().item() for score in layer.sim_scores[count:]]
            rows.append({'layer': layer.name, 'score': sum(scores) / len(scores)})

        return Result('similarity', rows, values = ['score'], info = {'sim_method': sim_method, 'dim': dim})


    def initiate_feature_recoding(self, layer, path, post_proc = None):
        """
        Saves the features of the specified layer in the next forward pass.

        Args:
            layer: Layer to be processed.
        """
        self.get_layer(layer).record_features(path, post_proc)

    # Maybe do this for a batch of inputs instead of a single test_input
    def get_inter_features(self, test_input, layer, path = None, post_proc = None, **model_kwargs):
        """
        Returns the intermediate features of the specified layer, and saves them if there is a path.

        Args:
            test_input: Input tensor to be passed through the model.
            layer: Layer to be processed.
            path (optional): Folder Path to save the intermediate features. Saving needs a batch size of 1.
            post_proc (optional): Function that turns the saved features into a numpy image of shape
                [height, width] or [height, width, 3]. By default the channels are averaged.
            model_kwargs: Other arguments for the model, such as attention_mask.

        Returns:
            The output of the layer as a tensor on the CPU, before post_proc.
        """

        self.initiate_feature_recoding(layer, path, post_proc)

        layer = self.get_layer(layer)
        try:
            with evaluation_mode(self.model), torch.no_grad():
                _ = self.model(test_input, **model_kwargs)
            if layer.feature_hook is not None:
                raise self._did_not_run(layer)
            return layer.features
        finally:
            layer.stop_feature_recording()
            layer.features = None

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

        recorder = self.get_layer(layer)
        frames = []
        for sample in recorder.feats_archive.get_all_flows():
            image = cv2.imread(sample) if sample.endswith('.png') else None
            if image is None:
                print(f'Could not open image at path: {sample}')
            else:
                frames.append(image)

        if len(frames) == 0:
            raise ValueError(f"No feature images saved for layer {layer}. Call get_inter_features() first.")

        os.makedirs(self.save_path, exist_ok = True)
        name = recorder.name if recorder.index is None else recorder.index
        video_path = os.path.join(self.save_path, f'Layer{name}_feature_evolution.mp4')
        width, height = recorder.get_frame_size()
        vid_out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        if not vid_out.isOpened():
            raise RuntimeError(f'Could not open video writer for {video_path}')

        for image in frames:
            # The writer silently drops frames of any other size
            if image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height))
            vid_out.write(image)
        vid_out.release()


    def GradCAM_run(self, layer, input_tensor, target_class = None, **model_kwargs):
        """
        Generates a Grad-CAM heatmap for the specified layer.

        Supports classification outputs shaped (N, C) and segmentation outputs
        shaped (N, C, H, W) by reducing the selected class scores to a scalar
        before backpropagation. The layer is selected by index or name, and its output
        must be shaped (N, C, H, W).
        """

        target_module = self.get_layer(layer)
        hook = target_module.initiate_hooks()
        try:
            with evaluation_mode(self.model), torch.enable_grad():
                output = first_tensor(self.model(input_tensor, **model_kwargs))
        finally:
            hook.remove()

        if target_module.grad_archive.activations is None:
            raise self._did_not_run(target_module)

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

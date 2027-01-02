
# BBDecoder
![Main Image](https://raw.githubusercontent.com/sharjeel1999/BBDecoder/main/assets/unnamed.png)


[![Downloads](https://static.pepy.tech/personalized-badge/BBDecoder?period=total&units=international_system&left_color=grey&right_color=brightgreen&left_text=Downloads)](https://pepy.tech/project/BBDecoder)    [![PyPI](https://img.shields.io/pypi/v/BBDecoder)](https://pypi.org/project/BBDecoder/)   [![PyPI - Python Version](https://img.shields.io/pypi/pyversions/BBDecoder)](https://pypi.org/project/BBDecoder/)

<p align="justify">
BBDecoder is a Python package designed to provide essential tools for visually analyzing various aspects of the training and testing processes of deep learning models. It offers functionalities to help researchers and developers gain insights into their model's performance and behavior through visualizations and metrics.



## Installation
```
pip install BBDecoder
```

This installs PyTorch and the other required packages. Some features need extra packages:

| Feature | Install with |
| --- | --- |
| Feature evolution videos | `pip install BBDecoder[video]` |
| `BiasScorer` | `pip install BBDecoder[bias]` |
| All of the above | `pip install BBDecoder[all]` |

`visualize_architecture()` also needs the [Graphviz program](https://graphviz.org/download/), which pip does not install.

## How to use

### Initialization

Start by passing the entire model. The model itself is not changed: layers are recorded with PyTorch hooks, which are removed after each analysis. Checkpoints keep working as usual.
```
from BBDecoder import Master_analyzer

model = resnet50().to(device)
wrapped_model = Master_analyzer(model, save_path = './analysis', input_size = (1, 3, 32, 32))
```
`model` is the model to be analyzed. `save_path` is the main path where all the analysis data will be saved. `input_size` is the shape of one input, used for the complexity summary and the architecture graph. `(3, 32, 32)` works as well. Sizes with four or more dimensions must include the batch dimension. Leave `input_size` out for models that don't take a single float tensor, such as language models. `depth` sets how many levels of nested layers are listed and drawn (3 by default).

### Selecting layers

Every function that takes `layer` or `layer_inds` accepts an index, a name, or a mix of both. Top-level layers have an index. Every layer has a name, including those inside blocks. Both are printed during initialization.

```
wrapped_model.get_sim(x, layer_inds = [0, 'layer1', 'layer3.0.conv2'], dim = 1)
```

This works for any model built from PyTorch modules, including transformers:

```
wrapped_model = Master_analyzer(gpt2, save_path = './analysis')
wrapped_model.get_sim(input_ids, layer_inds = ['transformer.h.0.attn', 'transformer.h.5.mlp'], dim = 1, attention_mask = mask)
```

If a layer returns several values, the first tensor is used. Extra arguments for the model, such as `attention_mask`, can be passed to `forward_propagation`, `get_sim`, `get_inter_features` and `GradCAM_run`.

To load a checkpoint that was saved from a model wrapped by an earlier version, use `load_matching_weights(model, checkpoint)` from `BBDecoder.utilities`.

### Working with results

Every analysis returns its data. The functions that save charts return the same data as well.

| Function | Returns |
| --- | --- |
| `get_collected_grads()`, `save_collected_grads()` | mean, max, L1 and L2 of each parameter in each iteration |
| `get_sim()` | similarity score of each layer |
| `get_comps()`, `save_comps_plots()` | operations and inference time of each layer |
| `get_weight_hist()`, `visualize_weight_hist()` | histogram bins of each weight |
| `get_inter_features()` | the features, as a tensor |
| `GradCAM_run()` | the heatmap, as an array |

Except for the last two, this is a `Result`, a small table:

```
result = wrapped_model.get_sim(x, layer_inds = [0, 'layer1'], dim = 1)
print(result)                     # shows the table
result['score']                   # one column
result.for_layer('layer1')        # one layer
result.to_csv('similarity.csv')
result.to_dataframe()             # needs pandas

result.save('similarity.json')
result = Result.load('similarity.json')
```

Compare runs side by side:

```
from BBDecoder import Result, compare_results
from BBDecoder.visualizer import plot_comparison, save_figure

table = compare_results({'baseline': baseline, 'pruned': pruned}, value = 'score')
save_figure(plot_comparison(table), 'comparison.png')
```

Send results to an experiment tracker:

```
result.log_to(SummaryWriter('runs'), step = epoch)   # TensorBoard
wandb.log(result.scalars())                          # one number per layer
```

`BBDecoder.visualizer` also has `plot_gradient_flow`, `plot_gradient_norms`, `plot_weight_hist` and `plot_comps`. Each takes a result and returns a matplotlib figure that you can change before saving.

### Gradient analysis

`wrapped_model.backward_propagation()` can be used to get gradients of each layer and also the L1 and L2 norms of the gradient for each itteration.

```
for data in tqdm(train_loader):
    inputs, labels = data
    inputs, labels = inputs.to(device), labels.to(device)
    
    outputs = wrapped_model.forward_propagation(inputs)
    loss = F.cross_entropy(outputs, labels)

    optimizer.zero_grad()
    wrapped_model.backward_propagation(loss, collect_grads = True, layer_inds = [0, 1, 2, 3, 4, 5, 6])
    optimizer.step()
    losses.append(loss.item())
    
print('Epoch: ', epoch)
print('Average Loss: ', sum(losses)/len(losses))
wrapped_model.save_collected_grads(ep = epoch, save_folder = './gradients')
```

The graphs will be saved directly in the `save_folder` path, by default `save_folder = None` if a new path is not specified then the graphs will be saved on a separate folder in the path specified during `Master_analyzer` initialization.

`collect_grads = True` is grads need to be collected other wise `False`. `layer_inds` is the list of layers that need to be analyzed. Setting `collect_grads = True` needs to be accompanied by `wrapped_model.save_collected_grads()` to actually save the collected data. The gradient axis fits the largest gradient. Use `y_max`, such as `y_max = 0.02`, to zoom in on small gradients.

![Grad](https://raw.githubusercontent.com/sharjeel1999/BBDecoder/main/assets/model_gradients.jpg)

_Mean and Max gradients through layers accross the entire dataset._

L1 and L2 norms of each selected layer in the model can highlight the stability of the training process.

![Grad](https://raw.githubusercontent.com/sharjeel1999/BBDecoder/main/assets/Gradient_norms.jpg)

_L1 and L2 norms differentiating between stable and unstable training process._

### Weight histograms

`wrapped_model.visualize_weight_hist(layer_inds, save_folder)` can be used to save weight histograms for the layers specified in `layer_inds`. `save_folder = None` by default, results will be saved in the path specified during initialization if no path specified.

Weight histograms can be used to identify saturation, divergence and clustering in layer weights. Weights clustering at extreme ends can saturate activation functions. Clustering of weights around certain values in convolution operation can point towards kernels with similar values, this would prevent the network to distinguish between subtle features.

![Grad](https://raw.githubusercontent.com/sharjeel1999/BBDecoder/main/assets/weight_hist.jpg)

_Weight histograms of multi-layer perceptrons and convolutional layers._



### Divergence calculation

`get_sim(x, layer_inds, dim, sim_method = 'kl_divergence')` function can be used to calculate how similar the features are accross a certain dimension, this can be used to perform studies similar to [vision transformers with patch diversificattion](https://arxiv.org/pdf/2104.12753).

forward propagation on the input `x` will generate features, the features similarity accross dimension `dim` will be calculated on the intermediate features of `layer_inds`. With `'kl_divergence'`, 0 means identical features and larger values mean that they differ more. With `'cosine'`, 1 means identical features.

```
wrapped_model.get_sim(inputs[:1].to(device), layer_inds = [0, 1, 2, 3, 4, 5, 6], dim = 1)
```


### Get Intermediate Features

You can easily record intermediate features from each layer in the model through `get_inter_features(test_input, layer, path = None, post_proc = None)`. `test_input` is the input you want to use to extract the features, the output features of `layer` are returned, and also stored at `path` if you give one. `post_proc` is a function applied to the output features of `layer` before they are saved. It must return a numpy image. By default the channels are averaged into one image. Features that are not images are saved as `.npy` files.


For example if you want to check the intermediate features of a certain layer after a training loop you can do so as follows
```
for epoch in EPOCHS:
    for data in tqdm(train_loader):
                .
                .
            training logic
                .
                .

    sample = torch.tensor(test_sample)
    sample = sample.unsqueeze(0).to(device).float()
    wrapped_model.get_inter_features(sample, layer = 9, path = './saves', post_proc = post_proc_function)
```

You can also generate a small video on how your intermediate features evolved throughout the entire training process. By using the `compile_feature_evolution(layer, fps)` function. This function compiles all of the previously stored features of a certain specified layer.

```
for epoch in EPOCHS:
    for data in tqdm(train_loader):
                .
                .
            training logic
                .
                .

    sample = torch.tensor(test_sample)
    sample = sample.unsqueeze(0).to(device).float()
    wrapped_model.get_inter_features(sample, layer = 9, path = './saves', post_proc = post_proc_function)


# Compiles all of the previously stored features of layer with index 9 after each epoch.
wrapped_model.compile_feature_evolution(layer = 9, fps = 5) 
```

"""
Charts of analysis results. Each function takes a result and returns a matplotlib
figure, which can be shown, changed, or saved with save_figure().
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# One color per run, in a fixed order that stays readable with color blindness
RUN_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']


def save_figure(fig, path):
    """Saves a figure, creates its folder if needed, and closes the figure."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok = True)
    fig.savefig(path)
    plt.close(fig)


def plot_gradient_flow(result, y_max = None):
    """
    Mean and max gradient of each parameter over all collected iterations.

    Args:
        result: Result of get_collected_grads().
        y_max (optional): Top of the gradient axis, to zoom in on small gradients.
            By default the axis fits the largest gradient.
    """
    summary = result.summary()
    # Max of the Max grads !! or mean of max grads??
    max_grads, ave_grads = np.array(summary['max']), np.array(summary['mean'])
    positions = np.arange(len(summary))

    fig, ax = plt.subplots(figsize=(15, 6)) # (width, height)
    ax.bar(positions, max_grads, alpha=0.1, lw=1, color="c")
    ax.bar(positions, ave_grads, alpha=0.1, lw=1, color="b")
    ax.hlines(0, -0.5, len(summary)-0.5, lw=2, color="k")
    ax.set_xticks(positions, summary['layer'], rotation="vertical")
    ax.set_xlim(left=-0.5, right=len(summary)-0.5)
    top = y_max if y_max is not None else max_grads.max() * 1.05
    if np.isfinite(top) and top > 0:
        ax.set_ylim(bottom = -0.05 * top, top = top)
    ax.set_xlabel("Layers")
    ax.set_ylabel("average gradient")
    ax.set_title("Gradient flow")
    ax.grid(True)
    ax.legend([Line2D([0], [0], color="c", lw=4),
               Line2D([0], [0], color="b", lw=4),
               Line2D([0], [0], color="k", lw=4)], ['max-gradient', 'mean-gradient', 'zero-gradient'])
    fig.tight_layout()
    return fig


def plot_gradient_norms(result, layer):
    """L1 and L2 norm of one parameter in each iteration, from get_collected_grads()."""
    rows = result.for_layer(layer)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title(f"Gradient norm (Layer {layer})")
    ax.set_xlabel('Iterations')
    ax.set_ylabel("Gradient Norm")
    ax.plot(rows['iteration'], rows['l1'], label='L1', color='blue')
    ax.plot(rows['iteration'], rows['l2'], label='L2', color='orange')
    ax.legend()
    ax.grid(True)
    return fig


def plot_weight_hist(result, layer):
    """Histogram of one weight, from get_weight_hist()."""
    rows = result.for_layer(layer)
    starts, ends = np.array(rows['bin_start']), np.array(rows['bin_end'])

    fig, ax = plt.subplots()
    ax.bar(starts, rows['count'], width = ends - starts, align = 'edge')
    ax.set_title(f"Weight Histogram - {layer}")
    ax.set_xlabel("Weight Value")
    ax.set_ylabel("Frequency")
    ax.grid(True)
    return fig


def plot_comps(result):
    """Operations and inference time of each layer, from get_comps()."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, column, title, label in ((axes[0], 'macs', 'MACs per Layer', 'MACs'),
                                     (axes[1], 'inf_time', 'Inference Time per Layer', 'Inference Time (seconds)')):
        ax.bar(result['layer'], result[column])
        ax.set_title(title)
        ax.set_xlabel('Layer')
        ax.set_ylabel(label)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y')
    fig.tight_layout()
    return fig


def plot_comparison(comparison):
    """One group of bars per layer and one bar per run, from compare_results()."""
    runs = [column for column in comparison.columns if column != 'layer']
    if len(runs) > len(RUN_COLORS):
        raise ValueError(f"The chart fits up to {len(RUN_COLORS)} runs, got {len(runs)}. Compare fewer runs at a time.")

    positions = np.arange(len(comparison))
    height = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(10, 1.5 + len(comparison) * max(0.3, 0.2 * len(runs))), layout='constrained')
    for i, run in enumerate(runs):
        values = [np.nan if v is None else v for v in comparison[run]]
        ax.barh(positions + (i - (len(runs) - 1) / 2) * height, values, height = height * 0.9,
                color = RUN_COLORS[i], label = run)

    ax.set_yticks(positions, comparison['layer'])
    ax.invert_yaxis()  # first layer at the top
    ax.set_xlabel(comparison.info['value'])
    ax.set_title(f"{comparison.info['analysis']}: {comparison.info['value']} per layer")
    ax.grid(axis='x', alpha = 0.3)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    if len(runs) > 1:
        fig.legend(loc='outside lower center', ncols=3, frameon=False)
    return fig

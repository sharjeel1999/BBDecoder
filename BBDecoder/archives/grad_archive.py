import torch

from ..utilities import first_tensor, replace_first_tensor

class GradArchive():
    """An archive that stores gradients of solutions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.activations = None
        self.gradients = None

    def _hook_activations(self, module, input, output):
        activations = first_tensor(output)
        if not activations.requires_grad:
            activations = activations.detach().requires_grad_()
        self.activations = activations
        # The rest of the model gets a copy, so in-place layers can't overwrite the activations
        return replace_first_tensor(output, activations.clone())

    def record_gradients(self, target_score):
        self.gradients = torch.autograd.grad(target_score, self.activations)[0]

    def get_local_heatmap(self):
        if self.activations is None or self.gradients is None:
            raise ValueError("Activations or gradients have not been recorded. Ensure that you initiate gradcam.")
        
        if self.activations.dim() != 4:
            raise ValueError(f"Grad-CAM needs a layer with (N, C, H, W) output, got shape {tuple(self.activations.shape)}.")

        # Compute the weights
        weights = torch.mean(self.gradients, dim = (2, 3), keepdim=True)  # Global average pooling over width and height
        
        # Compute the weighted sum of activations
        weighted_activations = weights * self.activations
        heatmap = torch.sum(weighted_activations, dim = 1)  # Sum over the channel dimension
        
        # Apply ReLU
        heatmap = torch.relu(heatmap)
        
        # Normalize the heatmap to [0, 1]
        heatmap_min, heatmap_max = heatmap.min(), heatmap.max()
        if heatmap_max - heatmap_min > 0:
            heatmap = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)
        else:
            heatmap = torch.zeros_like(heatmap)
        
        return heatmap.cpu().detach().numpy()
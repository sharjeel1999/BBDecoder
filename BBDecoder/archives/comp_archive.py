import time
import torch
from torch.utils.flop_counter import FlopCounterMode

from ..utilities import evaluation_mode


class CompArchive():
    def __init__(self):
        self.memory = None
        self.flops = None
        self.inf_time = None

    def record_comps(self, layer, x, args=(), kwargs=None):
        """
        Counts multiply-accumulate operations for convolutions, matrix products and
        attention. Normalization, pooling and activations are not counted.
        """
        counter = FlopCounterMode(display = False)
        # evaluation mode keeps this extra pass from updating batch norm statistics
        with evaluation_mode(layer), torch.no_grad(), counter:
            layer(x, *args, **(kwargs or {}))
        # PyTorch counts a multiply and an add separately
        self.flops = counter.get_total_flops() // 2

    def record_inf_time(self, layer, x, args=(), kwargs=None):
        with evaluation_mode(layer), torch.no_grad():
            start_time = time.perf_counter()
            layer(x, *args, **(kwargs or {}))
            self.inf_time = time.perf_counter() - start_time

    def get_comps(self):
        comps_info = {
            'flops': self.flops,
            'inf_time': self.inf_time
        }
        return comps_info

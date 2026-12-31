import time


class CompArchive():
    """
    Measures one layer with hooks while the model runs. A layer that runs several
    times in one pass is measured as the sum of its runs.
    """
    def __init__(self):
        self.memory = None
        self.reset()

    def reset(self):
        self.flops = None
        self.inf_time = None

    def record_comps(self, layer, counter):
        """
        Counts multiply-accumulate operations for convolutions, matrix products and
        attention. Normalization, pooling and activations are not counted.

        Args:
            layer: Layer to be measured.
            counter: The FlopCounterMode that the model runs under.

        Returns:
            The hooks, to be removed after the pass.
        """
        def add(amount):
            # PyTorch counts a multiply and an add separately
            self.flops = (self.flops or 0) + amount // 2

        return self._measure(layer, counter.get_total_flops, add)

    def record_inf_time(self, layer):
        """Times the layer. Returns the hooks, to be removed after the pass."""
        def add(amount):
            self.inf_time = (self.inf_time or 0) + amount

        return self._measure(layer, time.perf_counter, add)

    def _measure(self, layer, read, add):
        starts = []

        def before(module, inputs):
            starts.append(read())

        def after(module, inputs, output):
            add(read() - starts.pop())

        return [layer.register_forward_pre_hook(before), layer.register_forward_hook(after)]

    def get_comps(self):
        comps_info = {
            'flops': self.flops,
            'inf_time': self.inf_time
        }
        return comps_info

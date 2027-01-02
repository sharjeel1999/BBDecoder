import csv
import json
import os

import numpy as np


def _plain(value):
    """Turns numpy and torch numbers into Python numbers, so they can be saved."""
    return value.item() if hasattr(value, 'item') else value


def _format(value):
    return f'{value:.4g}' if isinstance(value, float) else str(value)


class Result:
    """
    The outcome of an analysis, as a table with one dictionary per row.

    Attributes:
        kind: What was analyzed: 'gradients', 'similarity', 'comps', 'weight_hist' or 'comparison'.
        rows: List of dictionaries, one for each row. Every row has a 'layer'.
        values: Names of the columns that hold one measured number per layer.
        info: Settings of the analysis, such as the similarity method.
    """
    def __init__(self, kind, rows, values = (), info = None):
        self.kind = kind
        self.rows = [{k: _plain(v) for k, v in row.items()} for row in rows]
        self.values = list(values)
        self.info = dict(info or {})

    @property
    def columns(self):
        return list(self.rows[0]) if self.rows else []

    @property
    def layers(self):
        """Names of the layers in the table, without repeats."""
        return list(dict.fromkeys(row['layer'] for row in self.rows))

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, column):
        """Returns a column as a list, such as result['layer']."""
        if column not in self.columns:
            raise KeyError(f"No column '{column}'. The columns are: {', '.join(self.columns)}.")
        return [row[column] for row in self.rows]

    def __repr__(self, max_rows = 30):
        info = ''.join(f', {k} = {v}' for k, v in self.info.items())
        table = [self.columns] + [[_format(v) for v in row.values()] for row in self.rows[:max_rows]]
        widths = [max(len(line[i]) for line in table) for i in range(len(self.columns))]
        lines = [f'{self.kind}{info}']
        lines += ['  '.join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table]
        if len(self.rows) > max_rows:
            lines.append(f'... {len(self.rows) - max_rows} more rows')
        return '\n'.join(lines)

    def for_layer(self, layer):
        """Returns the rows of one layer as a new result."""
        rows = [row for row in self.rows if row['layer'] == layer]
        if len(rows) == 0:
            raise ValueError(f"No results for layer '{layer}'. The layers are: {', '.join(self.layers)}.")
        return Result(self.kind, rows, self.values, self.info)

    def summary(self):
        """
        Returns one row per layer, by combining the iterations. The largest value is
        kept for 'max', and the other values are averaged.
        """
        if 'iteration' not in self.columns:
            return self
        groups = {}
        for row in self.rows:
            groups.setdefault(row['layer'], []).append(row)
        rows = [{'layer': layer, **{v: (np.max if v == 'max' else np.mean)([row[v] for row in group]) for v in self.values}}
                for layer, group in groups.items()]
        return Result(self.kind, rows, self.values, self.info)

    # ----- Saving and exporting -----

    def save(self, path):
        """Saves the result as a json file, to be opened again with Result.load(path)."""
        os.makedirs(os.path.dirname(path) or '.', exist_ok = True)
        with open(path, 'w') as file:
            json.dump({'kind': self.kind, 'info': self.info, 'values': self.values, 'rows': self.rows}, file, indent = 1)

    @classmethod
    def load(cls, path):
        with open(path) as file:
            return cls(**json.load(file))

    def to_csv(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok = True)
        with open(path, 'w', newline = '') as file:
            writer = csv.DictWriter(file, fieldnames = self.columns)
            writer.writeheader()
            writer.writerows(self.rows)

    def to_dataframe(self):
        """Returns the table as a pandas DataFrame. Needs pandas: pip install pandas"""
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError("to_dataframe needs pandas: pip install pandas") from e
        return pd.DataFrame(self.rows)

    def scalars(self):
        """
        Returns one number per layer and value, such as {'similarity/score/conv1': 0.2}.
        Experiment trackers accept this, such as wandb.log(result.scalars()).
        """
        if len(self.values) == 0:
            raise ValueError(f"A '{self.kind}' result does not have a single number per layer.")
        return {f"{self.kind}/{value}/{row['layer']}": row[value]
                for row in self.summary() for value in self.values if row[value] is not None}

    def log_to(self, writer, step = None):
        """
        Writes the result to TensorBoard.

        Args:
            writer: A torch.utils.tensorboard.SummaryWriter.
            step (optional): Step to log at, such as the epoch.
        """
        if self.kind != 'weight_hist':
            for name, value in self.scalars().items():
                writer.add_scalar(name, value, step)
            return

        for layer in self.layers:
            hist = self.for_layer(layer)
            counts, ends = np.array(hist['count']), np.array(hist['bin_end'])
            centers = (np.array(hist['bin_start']) + ends) / 2
            writer.add_histogram_raw(f'{self.kind}/{layer}', min = hist['bin_start'][0], max = ends[-1],
                                     num = counts.sum(), sum = (counts * centers).sum(),
                                     sum_squares = (counts * centers ** 2).sum(),
                                     bucket_limits = ends.tolist(), bucket_counts = counts.tolist(),
                                     global_step = step)


def compare_results(results, value = None):
    """
    Puts the same measurement of several runs side by side, with one column per run.

    Args:
        results: Dictionary of results of the same kind, such as {'baseline': a, 'pruned': b}.
        value (optional): Column to compare, such as 'max'. Default: the first value of the result.

    Returns:
        A result with one row per layer. A layer that a run does not have is None.
    """
    if len(results) == 0:
        raise ValueError("Pass at least one result to compare.")
    if 'layer' in results:
        raise ValueError("A run can't be named 'layer'.")

    first = next(iter(results.values()))
    for name, result in results.items():
        if result.kind != first.kind or result.info != first.info:
            raise ValueError(f"'{name}' can't be compared with the first run: it is "
                             f"{result.kind} {result.info}, not {first.kind} {first.info}.")
    if len(first.values) == 0:
        raise ValueError(f"A '{first.kind}' result does not have a single number per layer.")
    if value is None:
        value = first.values[0]
    if value not in first.values:
        raise ValueError(f"No value '{value}'. The values are: {', '.join(first.values)}.")

    runs = {name: {row['layer']: row[value] for row in result.summary()} for name, result in results.items()}
    layers = dict.fromkeys(layer for run in runs.values() for layer in run)
    rows = [{'layer': layer, **{name: run.get(layer) for name, run in runs.items()}} for layer in layers]
    return Result('comparison', rows, info = {'analysis': first.kind, 'value': value, **first.info})

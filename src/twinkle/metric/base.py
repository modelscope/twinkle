# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any, Dict, List, Union

from twinkle import torch_util
from twinkle.data_format import InputFeature, ModelOutput


def format_grad_norm(grad_norm: float) -> str:
    """Six fixed decimals; a nonzero norm below 1e-6 in magnitude would print as 0.000000, so it is
    shown in scientific notation instead."""
    return f'{grad_norm:.6f}' if grad_norm == 0 or abs(grad_norm) >= 1e-6 else f'{grad_norm:.3e}'


class Metric:

    def __init__(self, device_mesh, process_group, **kwargs):
        self.process_group = process_group
        self.device_mesh = device_mesh

    def accumulate(self, inputs: Union[InputFeature, List[InputFeature]], outputs: ModelOutput, **kwargs):
        ...

    def calculate(self):
        ...

    def reset(self):
        ...

    def gather_results(self, local_results: List[Dict[str, Any]]):
        if self.device_mesh is not None and self.process_group is not None:
            all_results = torch_util.gather_object(local_results, self.device_mesh, self.process_group)
        else:
            all_results = local_results
        return all_results

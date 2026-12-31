# Copyright (c) ModelScope Contributors. All rights reserved.
from unittest.mock import patch

import numpy as np
import torch

from twinkle.protocol import json_utils


def test_json_safe_skips_tensor_elements_but_recurses_into_object_arrays():
    tensor = torch.tensor([[1., -2.]], requires_grad=True)
    objects = np.empty(1, dtype=object)
    objects[0] = tensor
    with patch.object(json_utils, 'json_safe', wraps=json_utils.json_safe) as convert:
        assert convert(objects) == [[[1., -2.]]]
        assert convert.call_args_list[-1].args[0] is tensor
    assert json_utils.json_safe(torch.tensor(3)) == 3
    assert json_utils.json_safe(torch.empty(2, 0)) == [[], []]

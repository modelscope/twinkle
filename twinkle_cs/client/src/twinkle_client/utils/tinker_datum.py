# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import numpy as np
from tinker import types

from twinkle.data_format.input_feature import InputFeature


def input_feature_to_datum(input_feature: InputFeature) -> types.Datum:
    """Convert an input feature to a Datum.

    Assumes a single sequence in ``input_ids``; labels of ``-100`` are masked
    with zero weights so ``datum_to_input_feature`` round-trips the labels.
    Preprocessed image tensors (``pixel_values``, ``image_grid_thw``) are packed
    into ``loss_fn_inputs`` so the server can restore them.
    """

    # 1. Build ModelInput from input_ids
    input_ids = input_feature['input_ids']
    if isinstance(input_ids, np.ndarray):
        tokens = input_ids.astype(np.int64).flatten().tolist()
    elif isinstance(input_ids, list):
        # If it's a batched shape [B, T], take the first sequence by
        # convention; otherwise treat it as a flat token list.
        if input_ids and isinstance(input_ids[0], list):
            tokens = [int(t) for t in input_ids[0]]
        else:
            tokens = [int(t) for t in input_ids]
    else:
        tokens = np.asarray(input_ids.cpu(), dtype=np.int64).flatten().tolist()

    model_input = types.ModelInput.from_ints(tokens)

    # 2. Build loss_fn_inputs from labels (if present)
    loss_fn_inputs: types.LossFnInputs = {}

    if 'labels' in input_feature and input_feature['labels'] is not None:
        labels_raw = input_feature['labels']
        if isinstance(labels_raw, np.ndarray):
            labels_arr = labels_raw.astype(np.int64)
        elif isinstance(labels_raw, list):
            labels_arr = np.asarray(labels_raw, dtype=np.int64)
        else:
            labels_arr = np.asarray(labels_raw.cpu(), dtype=np.int64)

        labels_arr = labels_arr.reshape(-1)

        # Truncate labels to the token length; shorter labels simply leave
        # trailing tokens without loss.
        if labels_arr.shape[0] > len(tokens):
            labels_arr = labels_arr[:len(tokens)]

        # Positions with label == -100 are considered padding/ignored.
        weights_arr = (labels_arr != -100).astype(np.float32)
        target_tokens_arr = np.where(labels_arr == -100, 0, labels_arr)

        loss_fn_inputs['target_tokens'] = types.TensorData.from_numpy(target_tokens_arr)
        loss_fn_inputs['weights'] = types.TensorData.from_numpy(weights_arr)

    # 3. Optionally pack multimodal tensors into loss_fn_inputs so that
    #    the server-side ``datum_to_input_feature`` can restore them.
    for key in ('pixel_values', 'image_grid_thw'):
        if key in input_feature and input_feature[key] is not None:
            value = input_feature[key]
            if hasattr(value, 'detach'):
                value = value.detach().cpu().numpy()
            elif not isinstance(value, np.ndarray):
                value = np.asarray(value)
            loss_fn_inputs[key] = types.TensorData.from_numpy(value)

    return types.Datum(loss_fn_inputs=loss_fn_inputs, model_input=model_input)

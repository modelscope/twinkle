# Copyright (c) ModelScope Contributors. All rights reserved.
import numpy as np
import sys
from typing import Any, List, Union

if sys.version_info[:2] <= (3, 11):
    # Pydantic requirements.
    from typing_extensions import TypedDict
else:
    from typing import TypedDict

InputType = Union[List[List[int]], List[int], np.ndarray, 'torch.Tensor']


class InputFeature(TypedDict, total=False):
    """The input features for the LLM/MLLM.

    Text-related fields:
        input_ids: The input token list.
        attention_mask: The attention mask of the input_ids.
        position_ids: The position ids of the input_ids, can be used to distinguish sentences.
        labels: The labels of the input_ids, used to calculate loss.
        completion_mask: Boolean array used in RL algorithms, indicate which tokens need to calculate loss.
        loss_scale: Optional per-token loss weights.
        channel: Optional sample group used for per-channel loss metrics.
        length: The length of input_ids -- one int per document when input_ids is 2-D (a multi-document
            reranker row), mirroring InputType's own list-of-lists shape.

    Multimodal model tensors use model-specific numerical fields such as pixel_values and input_features.
    """
    # Text-related fields
    input_ids: InputType
    attention_mask: InputType
    position_ids: InputType
    labels: InputType
    completion_mask: InputType
    loss_scale: InputType
    channel: Any
    length: Union[int, List[int]]
    routed_experts: InputType

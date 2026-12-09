# Copyright (c) ModelScope Contributors. All rights reserved.
"""The forward-task registry: each task's processor-side DATA contract in one row.

Must stay importable from the processor layer; model-layer behaviour lives in
``twinkle.model.tasks`` (the two registries cover the same task set and check so at lookup).
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class TaskSpec:
    """The processor-side contract of one forward task."""

    #: False when the forward output is not a vocab distribution (classification/score heads,
    #: pooled embeddings, per-question decision scores), so logps gathering must be skipped.
    requires_logps: bool = True
    #: False when labels are question/record-level instead of token-level, and the forward
    #: output is already reduced per sample (no sequence axis to pack, unpack or merge).
    token_level_labels: bool = True
    #: ``InputProcessor`` method name for the task's post-forward reduction; None = none.
    postprocess: Optional[str] = None
    #: Readout kinds the task allows: 'task_head' (attachable head fed via a one-shot hook inside
    #: the strategy wrap) or 'task_forward' (load-time custom forward). Empty = legacy patch path.
    readout: Tuple[str, ...] = ()
    #: False when a dataloader unit must reach the forward WHOLE (inputs encoded inside forward,
    #: or labels organized per record), so the micro-batch planner must not split it.
    micro_batchable: bool = True


TASKS = {
    'causal_lm':
    TaskSpec(),
    # value/seq_cls/reranker are dual-path: legacy self-built head vs attached-head readout,
    # decided at forward time by whether the model carries the head (TaskSpec.carries_task_head).
    'value':
    TaskSpec(requires_logps=False, readout=('task_head', )),
    'embedding':
    TaskSpec(
        requires_logps=False, token_level_labels=False, postprocess='_postprocess_embedding', micro_batchable=False),
    'seq_cls':
    TaskSpec(
        requires_logps=False, token_level_labels=False, postprocess='_postprocess_seq_cls', readout=('task_head', )),
    'reranker':
    TaskSpec(
        requires_logps=False, token_level_labels=False, postprocess='_postprocess_seq_cls', readout=('task_head', )),
    'generative_reranker':
    TaskSpec(requires_logps=False, token_level_labels=False, postprocess='_postprocess_generative_reranker'),
    # Decision loaders attach a plain head ('task_head') or a load-time custom forward
    # ('task_forward'); backends dispatch by these readout kinds, never by task name.
    'decision':
    TaskSpec(
        requires_logps=False, token_level_labels=False, readout=('task_head', 'task_forward'), micro_batchable=False),
}


def get_task_spec(task: Optional[str]) -> TaskSpec:
    """Look up a task's spec; ``None`` means the ``causal_lm`` default forward callers use."""
    spec = TASKS.get(task or 'causal_lm')
    if spec is None:
        raise ValueError(f'Unknown task={task!r}; expected one of: {", ".join(sorted(TASKS))}.')
    return spec

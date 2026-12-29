# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest

from twinkle.model.megatron.megatron import MegatronModel


@pytest.mark.parametrize(('is_training', 'expected_calls'), [(True, 1), (False, 0)])
@pytest.mark.parametrize('mtp_metrics', [{}, {'mtp_loss': 2.0, 'mtp_1_accept': 0.4}])
def test_calculate_metric_drains_mtp_only_for_training(is_training, expected_calls, mtp_metrics):
    """Training metrics include MTP by draining the tracker; eval metrics leave it untouched."""
    pop_calls = []

    def pop_mtp_metrics():
        pop_calls.append(1)
        return mtp_metrics

    model = SimpleNamespace(
        optimizer_group={
            '': SimpleNamespace(
                require_finalized=lambda operation: None,
                calculate_metrics=lambda training: {'loss': 1.5, 'grad_norm': 0.25},
            )
        },
        _get_default_group=lambda: '',
        pop_mtp_metrics=pop_mtp_metrics,
    )

    metrics = MegatronModel.calculate_metric(model, is_training=is_training)

    expected = {'loss': 1.5, 'grad_norm': 0.25}
    if is_training:
        expected.update(mtp_metrics)
    assert metrics == expected
    assert len(pop_calls) == expected_calls

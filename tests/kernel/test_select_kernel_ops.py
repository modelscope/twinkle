# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from twinkle.kernel import DEFAULT_KERNEL_CONFIG, select_kernel_ops


def test_keeps_only_the_named_ops():
    assert {target: choice.op for target, choice in select_kernel_ops(['fla']).items()} == {'fla': 'fla'}


def test_selects_every_target_of_an_op():
    expected = {target for target, choice in DEFAULT_KERNEL_CONFIG.items() if choice.op == 'rms_norm'}
    assert expected and set(select_kernel_ops(['rms_norm'])) == expected


@pytest.mark.parametrize('unknown', ['no_such_op', 'gated_rms_norm'])
def test_rejects_unknown_ops(unknown):
    with pytest.raises(ValueError, match='Unknown kernel ops'):
        select_kernel_ops(['fla', unknown])

import pytest

from cookbook.rsi.posttrain.sft import checked_metrics


def test_formatted_loss_and_gradient_metrics_become_finite_numbers():
    result = checked_metrics({'loss': '1.25', 'grad_norm': '0.5', 'total time elapse': '3 seconds'})
    assert result['loss'] == 1.25 and result['grad_norm'] == .5
    assert result['total time elapse'] == '3 seconds'


@pytest.mark.parametrize('value', ['nan', 'inf', float('nan')])
def test_nonfinite_loss_is_rejected_even_when_the_metric_logger_formats_it(value):
    with pytest.raises(FloatingPointError, match='Nonfinite'):
        checked_metrics({'loss': value})

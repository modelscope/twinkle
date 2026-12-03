import pytest

from cookbook.rsi.posttrain.policy import fit_messages


class Template:

    def encode(self, request, add_generation_prompt):
        return {'input_ids': list(range(sum(len(m['content']) for m in request['messages'])))}


def messages():
    return [{
        'role': 'system',
        'content': 'sys'
    }, {
        'role': 'user',
        'content': 'goal'
    }, {
        'role': 'assistant',
        'content': 'old question'
    }, {
        'role': 'tool',
        'content': 'old answer'
    }, {
        'role': 'assistant',
        'content': 'new'
    }, {
        'role': 'tool',
        'content': 'reply'
    }, {
        'role': 'user',
        'content': 'state'
    }]


def test_context_fit_keeps_complete_tool_exchanges_and_current_state():
    original = messages()
    fitted = fit_messages(original, [], Template(), 20)
    assert fitted == original[:2] + original[4:]
    assert fitted[2]['role'] != 'tool'
    assert fit_messages(original, [], Template(), 1000) == original
    assert fit_messages(original, [], Template(), 12) == original[:2] + original[-1:]


def test_current_state_too_large_returns_concrete_error():
    with pytest.raises(ValueError, match='context budget'):
        fit_messages(messages(), [], Template(), 1)

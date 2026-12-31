# Copyright (c) ModelScope Contributors. All rights reserved.
import os

import pytest

from twinkle.template import Template
from twinkle.template.contract import MaxLengthError


def _template(tokenizer):
    template = object.__new__(Template)
    template.processor = tokenizer
    template.enable_thinking = False
    return template


class _CharTokenizer:
    """Text -> one id per character; ``apply_chat_template`` is a role-tagged transcript."""

    def __init__(self, render=None):
        self._render = render

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        if self._render is not None:
            return self._render(messages, add_generation_prompt)
        text = ''.join(f"<{m['role']}>{m.get('content') or ''}" for m in messages)
        return text + ('<assistant>' if add_generation_prompt else '')

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids)


# ---------------------------------------------------------------- seam: same text, different token boundary

class _NewlineMergingTokenizer(_CharTokenizer):
    """Double newline is ONE token (id 1) while a single newline is another (id 10):
    identical text across the seam gets a different tokenization."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        text = ''.join(f"<{m['role']}>{m.get('content') or ''}" for m in messages)
        if add_generation_prompt:
            return text + '<assistant><think>\n'
        return text.replace('<assistant><think>', '<assistant><think>\n\n</think>')

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            if text.startswith('\n\n', i):
                ids.append(1)
                i += 2
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, ids, **kwargs):
        return ''.join('\n\n' if i == 1 else chr(i) for i in ids)


def test_render_delta_retokenizes_the_bridge_text_across_a_token_boundary():
    tok = _NewlineMergingTokenizer()
    template = _template(tok)
    history = [{'role': 'user', 'content': 'hi'}]
    reply = [{'role': 'assistant', 'content': '<think>done'}]
    served = tok.encode(tok.apply_chat_template(history, add_generation_prompt=True))
    bridge = template.render_delta(history, reply, gen_prompt_before=True, gen_prompt_after=False)
    canonical = tok.encode(tok.apply_chat_template(history + reply))
    # Ids differ from the canonical render (which merges the two newlines across the seam) ...
    assert served + bridge != canonical
    # ... but the text is exactly the canonical text, and the seam is tokenized as a decoder
    # continuing ``<think>\\n`` would: ``\\n`` then ``</think>``.
    assert tok.decode(served + bridge) == tok.decode(canonical)
    assert bridge[:2] == [ord('\n'), ord('<')]


def test_render_delta_falls_back_to_the_anchors_when_the_template_renders_no_text():
    """``render_text`` answering None (a template whose render is already partly token ids) hands
    the decision to the anchors instead of failing on the None; the anchors refuse this seam."""
    from twinkle.template.contract.encoding import render_delta

    tok = _NewlineMergingTokenizer()
    history = [{'role': 'user', 'content': 'hi'}]
    reply = [{'role': 'assistant', 'content': '<think>done'}]
    render = lambda messages, gen_prompt: tok.encode(tok.apply_chat_template(messages, add_generation_prompt=gen_prompt))
    text = lambda messages, gen_prompt: tok.apply_chat_template(messages, add_generation_prompt=gen_prompt)
    bridge = render_delta(history, reply, gen_prompt_before=True, gen_prompt_after=False, render=render,
                          render_text=text, encode=tok.encode)
    assert bridge[:2] == [ord('\n'), ord('<')]
    with pytest.raises(RuntimeError, match='non-monotonic render'):
        render_delta(history, reply, gen_prompt_before=True, gen_prompt_after=False, render=render,
                     render_text=lambda messages, gen_prompt: None, encode=tok.encode)


def _history_dependent_render(messages, gen_prompt):
    """Non-monotonic AND history-dependent: the LAST assistant turn is rendered bare while it is
    last, and decorated once a turn follows it; a following user turn quotes the decoration."""
    text = ''
    for i, m in enumerate(messages):
        if m['role'] == 'assistant':
            last = i == len(messages) - 1
            text += f"<assistant>{m.get('content') or ''}" if last else f"<assistant>({m.get('content') or ''})"
        elif m['role'] == 'user' and i and messages[i - 1]['role'] == 'assistant':
            text += f"<user>{m['content']}|re:({messages[i - 1].get('content') or ''})"
        else:
            text += f"<{m['role']}>{m.get('content') or ''}"
    return text + ('<assistant>' if gen_prompt else '')


def test_render_delta_still_refuses_a_real_rewrite_with_anchor_diagnostics():
    # No stand-in carries the history's assistant content, so no anchor reproduces the quoted
    # user turn: the refusal names every anchor it tried.
    template = _template(_CharTokenizer(_history_dependent_render))
    history = [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'x'}]
    with pytest.raises(RuntimeError, match='non-monotonic render.*anchor: bridge differs'):
        template.render_delta(history, [{'role': 'user', 'content': 'b'}], gen_prompt_before=False,
                              gen_prompt_after=True)


# ---------------------------------------------------------------- system messages

def test_render_delta_refuses_a_system_message_appended_mid_conversation():
    template = _template(_CharTokenizer())
    with pytest.raises(ValueError, match='system message after the first turn'):
        template.render_delta([{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}],
                              [{'role': 'system', 'content': 'late'}], gen_prompt_before=False,
                              gen_prompt_after=True)


def test_render_delta_accepts_a_system_message_that_opens_the_conversation():
    template = _template(_CharTokenizer())
    delta = template.render_delta([], [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}],
                                 gen_prompt_before=False, gen_prompt_after=True)
    assert delta


# ---------------------------------------------------------------- anchor from the real history

def test_render_delta_anchors_on_the_last_assistant_turn_of_the_history():
    calls = {'id': 'c1', 'type': 'function', 'function': {'name': 'f', 'arguments': {}}}
    history = [{'role': 'user', 'content': 'q'},
               {'role': 'assistant', 'content': '', 'tool_calls': [calls]}]
    appended = [{'role': 'tool', 'tool_call_id': 'c1', 'content': 'r'}]

    # A tool block renders only after an assistant turn with tool_calls, and the history's
    # render is non-monotonic; only the anchor from the real last assistant turn can stand in.
    def render(messages, gen_prompt):
        has_calls = any(m.get('tool_calls') for m in messages)
        text = ''
        for m in messages:
            if m['role'] == 'assistant' and m.get('tool_calls'):
                text += '<assistant><call>'
            elif m['role'] == 'assistant':
                text += '<assistant>' + (m.get('content') or '')
            elif m['role'] == 'tool':
                text += '<tool><call>' if has_calls else '<tool><broken>'
            else:
                text += f"<{m['role']}>{m.get('content') or ''}"
        if gen_prompt:
            text += '<assistant>'
        return text

    template = _template(_CharTokenizer(render))
    bridge = template.render_delta(history, appended, gen_prompt_before=False, gen_prompt_after=True)
    assert template.processor.decode(bridge) == '<tool><call><assistant>'


def test_render_delta_reports_a_refused_anchor_inside_the_final_error():
    calls = {'id': 'c1', 'type': 'function', 'function': {'name': 'f', 'arguments': {}}}

    def render(messages, gen_prompt):
        # The template refuses a tool response not answering a tool_calls turn; the refusal
        # must be reported instead of aborting the remaining anchors.
        for i, message in enumerate(messages):
            if message['role'] == 'tool' and not messages[i - 1].get('tool_calls'):
                raise ValueError('a tool response must follow a tool_calls turn')
        return _history_dependent_render(messages, gen_prompt)

    template = _template(_CharTokenizer(render))
    history = [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'x', 'tool_calls': [calls]}]
    with pytest.raises(RuntimeError, match='non-monotonic render.*1-message anchor: ValueError: a tool response'):
        template.render_delta(history, [{'role': 'tool', 'tool_call_id': 'c1', 'content': 'r'}],
                              gen_prompt_before=False, gen_prompt_after=True)


# ---------------------------------------------------------------- append_completion(message=)

class _CharProcessor(_CharTokenizer):
    all_special_tokens = ()
    model_info = None


def test_append_completion_with_a_decoded_message_skips_the_decoder_and_keeps_the_bookkeeping():
    template = _template(_CharProcessor())
    template.max_length = None
    template.truncation_strategy = 'raise'
    template.task_type = 'causal_lm'
    prompt = {'messages': [{'role': 'user', 'content': 'hi'}], 'input_ids': [1, 2], 'labels': [2, -100],
              'engine_input_ids': [1, 2], 'reasoning_started': False}
    reply = {'role': 'assistant', 'content': 'yo', 'reasoning_content': 'thought'}
    feature = template.append_completion(prompt, [3, 4], appended_as='demonstration', message=reply)
    assert feature['messages'][-1] == reply
    assert feature['engine_input_ids'] == [1, 2, 3, 4]
    assert feature['input_ids'] == [1, 2, 3, 4]
    assert 'reasoning_started' in feature


def test_append_completion_with_a_decoded_message_recomputes_reasoning_started():
    """The flag describes the whole sequence: a decoded turn that closes the reasoning block the
    prompt had open must flip it, not carry the prompt's value over."""
    template = _template(_CharProcessor())
    template.max_length = None
    template.truncation_strategy = 'raise'
    template.task_type = 'causal_lm'
    template._reasoning_started = lambda ids: ids[-1] != 4  # the appended turn closes the block
    prompt = {'messages': [{'role': 'user', 'content': 'hi'}], 'input_ids': [1, 2], 'labels': [2, -100],
              'reasoning_started': True}
    reply = {'role': 'assistant', 'content': 'yo', 'reasoning_content': 'thought'}
    feature = template.append_completion(prompt, [3, 4], message=reply)
    assert feature['reasoning_started'] is False


def test_append_completion_rejects_a_non_assistant_decoded_message():
    template = _template(_CharProcessor())
    template.max_length = None
    template.truncation_strategy = 'raise'
    template.task_type = 'causal_lm'
    prompt = {'messages': [{'role': 'user', 'content': 'hi'}], 'input_ids': [1, 2], 'labels': [2, -100]}
    with pytest.raises(ValueError, match='assistant'):
        template.append_completion(prompt, [3], appended_as='demonstration', message={'role': 'user', 'content': 'x'})


# ---------------------------------------------------------------- project_sliced_messages input

@pytest.mark.parametrize('blocks', [False, True])
def test_truncated_messages_keep_arrow_content_type(blocks):
    from datasets import Dataset

    def render(messages, generation_prompt):
        text = ''.join(block['text'] for msg in messages for block in msg['content'])
        return {'input_ids': list(map(ord, text)), 'assistant_masks': [0] * len(text)}

    template = _template(_CharTokenizer(render))
    template.media_types = frozenset({'image'})
    template.use_chat_template = True
    template._template_support_assistant_tokens_mask = True
    template.preserve_thinking = None
    template.default_system = None
    template.task_type = 'causal_lm'
    template.max_length = 3
    template.truncation_strategy = 'right'

    def message(role, text):
        return {'role': role, 'content': [{'type': 'text', 'text': text}] if blocks else text}

    system = message('system', 's')
    short = [system, message('user', 'x'), message('assistant', 'a')]
    long = [system, message('user', 'xyz'), message('assistant', 'a')]
    data = Dataset.from_dict({'messages': [long, short]})
    encoded = data.map(template.batch_encode, batched=True, fn_kwargs={'add_generation_prompt': False})
    assert encoded[0]['messages'] == [system, message('user', 'xy')]
    assert encoded[1]['messages'] == short


_QWEN3 = '/mnt/nas3/.cache/modelscope/Qwen/Qwen3-0.6B'


@pytest.mark.skipif(not os.path.exists(_QWEN3), reason='needs the local Qwen3-0.6B tokenizer')
def test_split_truncation_projects_onto_the_collapsed_messages():
    from transformers import AutoTokenizer
    template = object.__new__(Template)
    template.processor = AutoTokenizer.from_pretrained(_QWEN3)
    template.config = None
    template.model_id = None
    template.max_length = 40
    template.truncation_strategy = 'split'
    template.task_type = 'causal_lm'
    template.use_chat_template = True
    template.enable_thinking = False
    template.preserve_thinking = None
    template.padding_side = 'right'
    template.media_types = frozenset()
    template._template_support_assistant_tokens_mask = False
    template.default_system = None
    sample = {'messages': [{'role': 'system', 'content': 'You are terse.'}, {'role': 'user', 'content': 'Say hi.'},
                          {'role': 'system', 'content': 'Also be polite.'},
                          {'role': 'assistant', 'content': 'Hello there, good friend, how are you doing today?'}]}
    chunks = template.encode(sample, add_generation_prompt=False)
    assert len(chunks) == 2
    # Two system messages went in; the first chunk carries the single collapsed one (with both
    # texts) and the roles of the sequence it actually kept.
    first = chunks[0]
    assert [m['role'] for m in first['messages']] == ['system', 'user', 'assistant']
    assert 'You are terse.' in first['messages'][0]['content'] and 'Also be polite.' in first['messages'][0]['content']
    labeled = [i for i, label in zip(first['input_ids'], first['labels']) if label != -100]
    # ``?`` is the first token of the second chunk.
    assert template.processor.decode(labeled, skip_special_tokens=False).endswith('how are you doing today')
    # The second chunk is the tail of the assistant turn alone -- no system re-inserted into it.
    assert [m['role'] for m in chunks[1]['messages']] == ['assistant']

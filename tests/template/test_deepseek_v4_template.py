# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regression tests for DeepSeek-V4 template content-block handling."""
import copy
from types import SimpleNamespace

import pytest

from twinkle.template import deepseek_v4_encoding as enc
from twinkle.template.deepseek_v4 import DeepseekV4Template, get_deepseek_v4_tokenizer


class _CharTokenizer:
    """Minimal deterministic character-level tokenizer for CPU unit tests."""

    def __init__(self):
        self._added: dict[str, int] = {
            enc.bos_token: 1000,
            enc.eos_token: 1001,
            enc.USER_SP_TOKEN: 1002,
            enc.ASSISTANT_SP_TOKEN: 1003,
            enc.thinking_start_token: 1004,
            enc.thinking_end_token: 1005,
        }
        self._id_to_special = {v: k for k, v in self._added.items()}
        self.vocab_size = 1000
        self.all_special_tokens = list(self._added.keys())

    def get_added_vocab(self) -> dict[str, int]:
        return dict(self._added)

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs) -> list[int]:
        del add_special_tokens, kwargs
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for token, token_id in self._added.items():
                if text.startswith(token, i):
                    ids.append(token_id)
                    i += len(token)
                    matched = True
                    break
            if not matched:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, token_ids, skip_special_tokens: bool = False, **kwargs) -> str:
        del kwargs
        parts: list[str] = []
        for token_id in token_ids:
            tid = int(token_id)
            if tid in self._id_to_special:
                if not skip_special_tokens:
                    parts.append(self._id_to_special[tid])
            else:
                parts.append(chr(tid))
        return ''.join(parts)


def _build_multimodal_deepseek_v4_template() -> DeepseekV4Template:
    template = DeepseekV4Template.__new__(DeepseekV4Template)
    template._encoding_model_dir = None
    template._processor_kwargs = {}
    template.processor = get_deepseek_v4_tokenizer(_CharTokenizer())
    template.config = SimpleNamespace(image_token_id=128000, max_position_embeddings=4096)
    template._init_common(
        model_id='mock/DeepSeek-V4.1',
        max_length=4096,
        truncation_strategy='raise',
        use_chat_template=True,
        enable_thinking=False,
        preserve_thinking=None,
        media_types=None,
        padding_side='right',
    )
    template.default_system = None
    template._test_support_assistant_tokens_mask()
    return template


def test_deepseek_v4_tokenizer_flattens_text_block_content_and_drops_content_blocks(tmp_path):
    """Text-only block lists flatten to str across roles and redundant content_blocks are dropped."""
    captured: list[list[dict]] = []
    encoding_dir = tmp_path / 'encoding'
    encoding_dir.mkdir()
    (encoding_dir / 'encoding_dsv4.py').write_text(
        'from twinkle.template import deepseek_v4_encoding as _base\n'
        'dsml_token = _base.dsml_token\n'
        'eos_token = _base.eos_token\n'
        'tool_calls_block_name = _base.tool_calls_block_name\n'
        'parse_message_from_completion_text = _base.parse_message_from_completion_text\n'
        'captured = []\n'
        'def encode_messages(messages, **kwargs):\n'
        '    captured.append([dict(m) for m in messages])\n'
        '    return _base.encode_messages(messages, **kwargs)\n',
        encoding='utf-8',
    )

    from twinkle.template.deepseek_v4 import load_deepseek_v4_encoding

    loaded_encoding = load_deepseek_v4_encoding(str(tmp_path))
    captured = loaded_encoding.captured

    tokenizer = get_deepseek_v4_tokenizer(_CharTokenizer(), str(tmp_path))
    messages = [
        {'role': 'system', 'content': [{'type': 'text', 'text': 'You are a helpful assistant.'}]},
        {
            'role': 'user',
            'content': [{'type': 'text', 'text': 'Hello '}, {'type': 'text', 'text': 'world!'}],
            'content_blocks': [{'type': 'text', 'text': 'redundant stale block'}],
        },
        {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Hi there!'}]},
        {'role': 'user', 'content': 'Check status'},
        {'role': 'tool', 'tool_call_id': 'call_1', 'content': [{'type': 'text', 'text': 'status=ok'}]},
        {'role': 'assistant', 'content': None},
    ]
    original_snapshot = copy.deepcopy(messages)

    prompt = tokenizer.apply_chat_template(messages, tokenize=False)

    assert messages == original_snapshot
    assert len(captured) == 1
    passed = captured[0]
    assert passed[0]['content'] == 'You are a helpful assistant.'
    assert passed[1]['content'] == 'Hello world!'
    assert 'content_blocks' not in passed[1]
    assert passed[2]['content'] == 'Hi there!'
    assert passed[3]['content'] == 'Check status'
    assert passed[4]['content'] == 'status=ok'
    assert passed[5]['content'] is None

    assert "[{'type':" not in prompt
    assert 'You are a helpful assistant.' in prompt
    expected_turn = (
        f'{enc.USER_SP_TOKEN}Hello world!'
        f'{enc.ASSISTANT_SP_TOKEN}{enc.thinking_end_token}Hi there!{enc.eos_token}'
    )
    assert expected_turn in prompt
    assert '<tool_result>status=ok</tool_result>' in prompt


def test_deepseek_v4_template_multimodal_config_encodes_pure_text_end_to_end():
    """Multimodal-config DeepSeek-V4.1 checkpoint encodes pure-text SFT trajectories cleanly."""
    template = _build_multimodal_deepseek_v4_template()
    assert template.is_multimodal is True

    sample = {
        'messages': [
            {'role': 'system', 'content': 'You are twinkle.'},
            {'role': 'user', 'content': 'Who are you?'},
            {'role': 'assistant', 'content': 'I am twinkle.'},
            {'role': 'user', 'content': 'Say ok.'},
            {'role': 'assistant', 'content': 'ok'},
        ],
    }

    encoded = template.encode(sample)
    decoded = template.decode(encoded['input_ids'], skip_special_tokens=False)

    assert "[{'type':" not in decoded
    assert decoded == (
        f'{enc.bos_token}You are twinkle.'
        f'{enc.USER_SP_TOKEN}Who are you?{enc.ASSISTANT_SP_TOKEN}{enc.thinking_end_token}'
        f'I am twinkle.{enc.eos_token}'
        f'{enc.USER_SP_TOKEN}Say ok.{enc.ASSISTANT_SP_TOKEN}{enc.thinking_end_token}'
        f'ok{enc.eos_token}'
    )

    # Labels are shifted by 1 in post-pipeline; verify assistant tokens are supervised and prompt tokens masked.
    labels = encoded['labels']
    supervised_ids = [int(tok) for tok in labels if int(tok) != -100]
    supervised_text = template.decode(supervised_ids, skip_special_tokens=False)
    assert 'You are twinkle.' not in supervised_text
    assert 'Who are you?' not in supervised_text
    assert 'I am twinkle.' in supervised_text
    assert 'ok' in supervised_text


@pytest.mark.parametrize(
    ('role', 'bad_content'),
    [
        ('user', [{'type': 'image', 'url': 'sample.png'}]),
        ('user', [{'type': 'text', 'text': 'describe'}, {'type': 'image_url', 'image_url': {'url': 'sample.png'}}]),
        ('user', [{'type': 'video', 'url': 'clip.mp4'}]),
        ('user', [{'type': 'audio', 'url': 'clip.wav'}]),
        ('user', ['raw string item']),
        ('user', [{'type': 'unknown_modality', 'payload': 'x'}]),
        ('system', [{'type': 'image', 'url': 'sample.png'}]),
        ('assistant', [{'type': 'image', 'url': 'sample.png'}]),
        ('tool', [{'type': 'image', 'url': 'sample.png'}]),
    ],
)
def test_deepseek_v4_tokenizer_rejects_unsupported_non_text_blocks(role, bad_content):
    tokenizer = get_deepseek_v4_tokenizer(_CharTokenizer())
    messages = [{'role': role, 'content': bad_content}]
    if role == 'tool':
        messages[0]['tool_call_id'] = 'call_1'

    with pytest.raises(ValueError, match=r'DeepSeek-V4 text-only encoding'):
        tokenizer.apply_chat_template(messages, tokenize=False)


def test_deepseek_v4_tokenizer_rejects_non_text_content_blocks():
    tokenizer = get_deepseek_v4_tokenizer(_CharTokenizer())
    messages = [
        {
            'role': 'user',
            'content': 'describe this',
            'content_blocks': [{'type': 'image', 'url': 'sample.png'}],
        },
    ]

    with pytest.raises(ValueError, match=r'DeepSeek-V4 text-only encoding'):
        tokenizer.apply_chat_template(messages, tokenize=False)

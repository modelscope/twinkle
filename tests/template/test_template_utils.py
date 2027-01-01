# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from twinkle.template.base import Template
from twinkle.template.utils import (
    TokenizeByPlaceHolder,
    TokenizeByRound,
    _coerce_ids_to_list,
    _convert_to_vlm_format,
    _is_vlm_processor,
    construct_template,
    jinja_assistant_ranges,
    transfer_to_standard_message,
)


class TestCoerceIdsToList:

    def test_one_dim_tensor_becomes_list(self):
        assert _coerce_ids_to_list(torch.tensor([1, 2, 3])) == [1, 2, 3]

    def test_single_sample_leading_dims_are_squeezed(self):
        assert _coerce_ids_to_list(torch.tensor([[4, 5]])) == [4, 5]
        assert _coerce_ids_to_list(torch.ones(1, 1, 2, dtype=torch.long)) == [1, 1]

    def test_multi_sample_tensor_is_rejected(self):
        with pytest.raises(ValueError, match='single-sample tensor'):
            _coerce_ids_to_list(torch.tensor([[1, 2], [3, 4]]))

    def test_non_tensor_passes_through(self):
        assert _coerce_ids_to_list([1, 2]) == [1, 2]


class TestConvertToVlmFormat:

    def test_string_content_is_wrapped_in_text_block(self):
        converted = _convert_to_vlm_format([{'role': 'user', 'content': 'hi'}])
        assert converted == [{'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]}]

    def test_block_content_and_missing_content_are_untouched(self):
        messages = [
            {'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]},
            {'role': 'user', 'tool_calls': []},
        ]
        assert _convert_to_vlm_format(messages) == messages


class TestIsVlmProcessor:

    def test_processor_with_image_processor_is_vlm(self):
        tokenizer = SimpleNamespace(tokenizer=object(), image_processor=object())
        assert _is_vlm_processor(tokenizer)

    def test_plain_tokenizer_is_not_vlm(self):
        assert not _is_vlm_processor(SimpleNamespace(tokenizer=object()))
        assert not _is_vlm_processor(object())


class TestTransferToStandardMessage:

    def test_plain_message_without_mm(self):
        message = {'role': 'user', 'content': 'hello'}
        transferred = transfer_to_standard_message(message, None, None, None, is_mm=False)
        assert transferred['content'] == [{'type': 'text', 'text': 'hello'}]
        assert transferred['role'] == 'user'

    def test_single_image_placeholder_splits_content(self):
        message = {
            'role': 'user',
            'content': 'before <img> after',
            'images': ['http://example.com/a.png'],
        }
        transferred = transfer_to_standard_message(message, '<img>', None, None, is_mm=True)
        assert transferred['content'] == [
            {'type': 'text', 'text': 'before '},
            {'type': 'image', 'url': 'http://example.com/a.png'},
            {'type': 'text', 'text': ' after'},
        ]

    def test_extra_placeholders_stay_as_literal_text(self):
        # Two placeholders but one image: the second placeholder must survive verbatim
        # instead of being silently swallowed.
        message = {'role': 'user', 'content': 'a <img> b <img> c', 'images': ['u1']}
        transferred = transfer_to_standard_message(message, '<img>', None, None, is_mm=True)
        assert transferred['content'] == [
            {'type': 'text', 'text': 'a '},
            {'type': 'image', 'url': 'u1'},
            {'type': 'text', 'text': ' b <img> c'},
        ]

    def test_none_media_entry_consumes_placeholder_without_block(self):
        message = {'role': 'user', 'content': 'a <img> b', 'images': [None]}
        transferred = transfer_to_standard_message(message, '<img>', None, None, is_mm=True)
        # The placeholder is consumed, no media block is emitted, and the surrounding
        # text survives as two separate blocks.
        assert transferred['content'] == [
            {'type': 'text', 'text': 'a '}, {'type': 'text', 'text': ' b'}]

    def test_whitespace_only_text_segments_are_dropped(self):
        message = {'role': 'user', 'content': '  <img>  ', 'images': ['u1']}
        transferred = transfer_to_standard_message(message, '<img>', None, None, is_mm=True)
        assert transferred['content'] == [{'type': 'image', 'url': 'u1'}]

    def test_mixed_media_types_are_ordered_by_position(self):
        message = {
            'role': 'user',
            'content': 'v <vid> i <img> tail',
            'images': ['img-url'],
            'videos': ['vid-url'],
        }
        transferred = transfer_to_standard_message(message, '<img>', '<vid>', None, is_mm=True)
        assert transferred['content'] == [
            {'type': 'text', 'text': 'v '},
            {'type': 'video', 'url': 'vid-url'},
            {'type': 'text', 'text': ' i '},
            {'type': 'image', 'url': 'img-url'},
            {'type': 'text', 'text': ' tail'},
        ]

    def test_empty_content_yields_no_blocks(self):
        message = {'role': 'user', 'content': ''}
        transferred = transfer_to_standard_message(message, '<img>', None, None, is_mm=True)
        assert transferred['content'] == []


class TestConstructTemplateSpecPath:
    # construct_template validates template_cls before the template_spec dispatch; unregistered
    # bare names raise the 'not registered in this worker' ValueError.

    def test_extra_kwargs_with_spec_are_rejected(self):

        class SpecTemplate(Template):
            pass

        with pytest.raises(TypeError, match='Unexpected TemplateSpec construction arguments'):
            construct_template(SpecTemplate, template_spec=object(), anything=1)

    def test_undotted_factory_path_is_rejected(self):
        with pytest.raises(ValueError, match='is not registered in this worker'):
            construct_template('NotDotted', template_spec=object())

    def test_non_template_class_is_rejected(self):
        with pytest.raises(TypeError, match='must be a Template instance, subclass or registered name'):
            construct_template(object, template_spec=object())

    def test_class_without_from_spec_is_rejected(self):

        class NoFromSpec(Template):
            pass

        with pytest.raises(TypeError, match='does not implement from_spec'):
            construct_template(NoFromSpec, template_spec=object())

    def test_from_spec_factory_receives_the_spec(self):
        marker = object()

        class WithFromSpec(Template):

            @classmethod
            def from_spec(cls, spec):
                assert spec is marker
                return 'built'

        assert construct_template(WithFromSpec, template_spec=marker) == 'built'


class TestTokenizeByPlaceHolderStatics:

    def test_find_subsequence_basic_and_offset(self):
        seq = [1, 2, 3, 1, 2, 3, 4]
        assert TokenizeByPlaceHolder.find_subsequence(seq, [1, 2, 3]) == 0
        assert TokenizeByPlaceHolder.find_subsequence(seq, [1, 2, 3], start=1) == 3
        assert TokenizeByPlaceHolder.find_subsequence(seq, [1, 2, 3], start=4) == -1
        assert TokenizeByPlaceHolder.find_subsequence(seq, [9]) == -1
        assert TokenizeByPlaceHolder.find_subsequence([1], [1, 2]) == -1

    def test_split_by_subsequence(self):
        assert TokenizeByPlaceHolder.split_by_subsequence([1, 9, 9, 2, 9, 9, 3], [9, 9]) == [[1], [2], [3]]
        assert TokenizeByPlaceHolder.split_by_subsequence([1, 2], [9]) == [[1, 2]]

    def test_build_labels_masks_template_parts(self):
        labels = TokenizeByPlaceHolder.build_labels([7, 1, 2, 8, 3, 4, 9], [[1, 2], [3, 4]])
        assert labels == [7, -100, -100, 8, -100, -100, 9]

    def test_build_labels_missing_part_raises(self):
        with pytest.raises(ValueError, match='Template part not found'):
            TokenizeByPlaceHolder.build_labels([1, 2], [[3]])


class _FakeTokenizer:

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def _char_ids(text):
    return [ord(c) for c in text]


def _placeholder_encode_func(trajectory, **kwargs):
    """Render each message as <role-marker> content <tail-marker>."""
    ids = []
    for message in trajectory['messages']:
        ids += [0] + _char_ids(message['content']) + [1]
    return {'input_ids': ids}


class TestTokenizeByPlaceHolderLabels:

    def _trajectory(self, contents):
        return {'messages': [
            {'role': 'user' if i % 2 == 0 else 'assistant', 'content': text}
            for i, text in enumerate(contents)
        ]}

    def test_assistant_spans_are_the_only_trained_tokens(self):
        trajectory = self._trajectory(['AB', 'XY', 'CD', 'EF'])
        full_ids, labels, _ = TokenizeByPlaceHolder.tokenize_with_assistant_labels(
            _FakeTokenizer(), _placeholder_encode_func, trajectory)
        assert full_ids == [0] + _char_ids('AB') + [1] + [0] + _char_ids('XY') + [1] \
            + [0] + _char_ids('CD') + [1] + [0] + _char_ids('EF') + [1]
        # Scaffolding stays masked; the trailing-assistant fixup recovers the tail marker
        # after 'EF' so the final assistant turn trains to the very end.
        expected = [-100] * 5 + _char_ids('XY') + [-100] * 6 + _char_ids('EF') + [1]
        assert labels == expected

    def test_non_terminal_assistant_keeps_template_tail_masked(self):
        trajectory = self._trajectory(['AB', 'XY', 'CD'])
        _, labels, _ = TokenizeByPlaceHolder.tokenize_with_assistant_labels(
            _FakeTokenizer(), _placeholder_encode_func, trajectory)
        # 'XY' is trained, everything else (including the tail marker after XY and the
        # final user turn) stays -100 because the trajectory does not end on assistant.
        trained = [i for i, label in enumerate(labels) if label != -100]
        xy_start = labels.index(ord('X'))
        assert trained == [xy_start, xy_start + 1]

    def test_assistant_with_multiple_text_items_is_rejected(self):
        trajectory = {'messages': [
            {'role': 'user', 'content': 'AB'},
            {'role': 'assistant', 'content': [
                {'type': 'text', 'text': 'a'}, {'type': 'text', 'text': 'b'}]},
        ]}
        with pytest.raises(ValueError, match='exactly one text item'):
            TokenizeByPlaceHolder.tokenize_with_assistant_labels(
                _FakeTokenizer(), _placeholder_encode_func, trajectory)


def test_jinja_assistant_ranges_ignore_preprocessing_loop():
    template = (
        '{% set ns = namespace(rows=[]) %}'
        '{% macro prepare(messages) %}{% for m in messages %}'
        '{% set ns.rows = ns.rows + [m] %}{% endfor %}{% endmacro %}'
        '{% set _ = prepare(messages) %}'
        '{% for m in ns.rows %}{{ m.role }}:{{ m.content }};{% endfor %}'
        '{% if add_generation_prompt %}assistant:{% endif %}')
    tokenizer = SimpleNamespace(get_chat_template=lambda *args, **kwargs: template, special_tokens_map={})
    messages = [{'role': 'user', 'content': 'ask'}, {'role': 'assistant', 'content': 'reply'}]
    text = 'user:ask;assistant:reply;'
    assert jinja_assistant_ranges(tokenizer, messages, {1}, text) == [(text.index('reply'), len(text))]


def _round_encode_func(trajectory, add_generation_prompt=False, **kwargs):
    # ChatML-style: assistant turns and the generation prompt share the same prefix tokens,
    # which is what TokenizeByRound relies on.
    ids = []
    for message in trajectory['messages']:
        if message['role'] == 'assistant':
            ids += [13, 14] + _char_ids(message['content']) + [12]
        else:
            ids += [10] + _char_ids(message['role']) + [11] + _char_ids(message['content']) + [12]
    if add_generation_prompt:
        ids += [13, 14]
    return {'input_ids': ids}


class TestTokenizeByRoundLabels:

    def _trajectory(self, contents):
        return {'messages': [
            {'role': 'user' if i % 2 == 0 else 'assistant', 'content': text}
            for i, text in enumerate(contents)
        ]}

    def test_only_assistant_content_is_trained(self):
        trajectory = self._trajectory(['AB', 'XY', 'CD'])
        full_ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(
            None, _round_encode_func, trajectory)
        # user turn: 10 'user' 11 'AB' 12 ; assistant prefix 13 14 ; then 'XY' 12.
        trained = [full_ids[i] for i, label in enumerate(labels) if label != -100]
        assert trained == _char_ids('XY') + [12]
        # The assistant prefix tokens must be excluded from training.
        prefix_positions = [i for i, token in enumerate(full_ids) if token in (13, 14)]
        assert all(labels[i] == -100 for i in prefix_positions)

    def test_empty_trajectory_labels_nothing(self):
        full_ids, labels, encoded = TokenizeByRound.tokenize_with_assistant_labels(
            None, _round_encode_func, {'messages': []})
        assert full_ids == []
        assert labels == []
        assert encoded == {}

    def test_add_generation_prompt_kwarg_is_consumed(self):
        # The caller may pass add_generation_prompt; TokenizeByRound pops it before
        # delegating to encode_func.
        trajectory = self._trajectory(['AB', 'XY'])
        full_ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(
            None, _round_encode_func, trajectory, add_generation_prompt=True)
        assert full_ids == _round_encode_func(trajectory)['input_ids']


    @staticmethod
    def _encode_round(tokenizer, partial, full, end=None):
        messages = [{'role': 'user'}, {'role': 'assistant'}]
        if end is not None:
            messages.append({'role': 'user'})

        def encode(trajectory, add_generation_prompt=False):
            if add_generation_prompt:
                return {'input_ids': partial}
            if end is not None and len(trajectory['messages']) == 2:
                return {'input_ids': end}
            return {'input_ids': full}

        ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(tokenizer, encode, {'messages': messages})
        assert ids == full
        return labels

    @pytest.mark.parametrize('partial, full, expected', [
        (['e4', 'b8', 'ad'], ['e4', 'b8', 'ae21'], None),
        (['f0', '9f', '98', '80'], ['f0', '9f', '98', '81'], None),
        (['61', 'efbfbd'], ['61', 'c3', 'a9'], None),
        (['c3a9f09f9880'], ['c3', 'a9f0', '9f', '98', '80'], 5),
        (['c3', 'a9'], ['c3', 'a921'], 2),
        (['e4', 'b8', 'ad', 'e4', 'b8', 'ad'], ['e4', 'b8', 'ad', 'e4', 'b8', 'ad21'], 6),
        (['e4', 'b8', 'ad', 'f0', '9f', '98', '80'], ['e4', 'b8', 'ad', 'f0', '9f', '98', '8021'], 7),
        (['c3', 'a9', 'f0', '9f', '98', '80'], ['c3', 'a9', 'f0', '9f', '98', '8021'], 6),
        (['e4b8ad'], ['e4', 'b8', 'ad'], 3),
        (['61', '62'], ['6162'], 1),
        (['61', '62', '63'], ['61', '62'], None),
        (['0a'], ['0a0a'], 1),
        (['61' * 10], ['61'] * 9 + ['6121'], 10),
    ])
    def test_byte_level_boundaries(self, partial, full, expected):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        # ByteLevel maps each UTF-8 byte to one vocabulary character, including continuation bytes.
        split = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        vocab = {}

        def ids(parts):
            text = bytes.fromhex(''.join(parts)).decode()
            pieces = split.pre_tokenize_str(text)[0][0]
            result = []
            for part in parts:
                size = len(part) // 2
                result.append(vocab.setdefault(pieces[:size], len(vocab)))
                pieces = pieces[size:]
            return result

        prefix, sequence = ids(partial), ids(full + ['5a'])
        backend = Tokenizer(models.WordLevel(vocab))
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        assert tokenizer.decode(prefix).encode() == bytes.fromhex(''.join(partial))
        assert tokenizer.decode(sequence).encode() == bytes.fromhex(''.join(full) + '5a')
        if expected is None:
            with pytest.raises(ValueError, match='not prefix-stable'):
                self._encode_round(tokenizer, prefix, sequence)
        else:
            assert self._encode_round(tokenizer, prefix, sequence) == [-100] * expected + [sequence[-1]]

    @pytest.mark.parametrize('end, expected', [([1, 2], [-100] * 3), ([1, 3, 2], [-100, 3, -100, -100])])
    def test_straddling_end_and_empty_turn(self, end, expected):
        tokenizer = SimpleNamespace(decode=lambda ids: ''.join({1: 'U', 2: '\n', 3: 'A', 4: '\n\n'}[i] for i in ids))
        assert self._encode_round(tokenizer, [1] if len(end) > 2 else end,
                                  end[:-1] + [4, 1], end) == expected

    def test_decode_preserves_metaspace_before_punctuation(self):
        from tokenizers import Tokenizer, decoders, models
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(models.WordLevel({'▁hello': 0, '▁': 1, '▁.': 2, '▁world': 3}))
        backend.decoder = decoders.Metaspace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=True)
        assert self._encode_round(tokenizer, [0, 1], [0, 2, 3]) == [-100, -100, 3]

    def test_incompatible_prefix(self):
        def decode(ids, **kwargs):
            return ''.join('PQA'[i] for i in ids if i or not kwargs.get('skip_special_tokens', True))

        for tokenizer in (None, SimpleNamespace(decode=decode)):
            with pytest.raises(ValueError, match='not prefix-stable'):
                self._encode_round(tokenizer, [0, 0, 1], [0, 0, 0, 0, 1, 2])

    def test_decode_work_is_bounded(self):
        from unittest.mock import Mock

        decode = Mock(side_effect=lambda ids, **kwargs: ''.join('a' if i else 'a' * 4096 for i in ids))
        with pytest.raises(ValueError, match='not prefix-stable'):
            self._encode_round(SimpleNamespace(decode=decode), [0], [1] * 4096)
        assert 0 < decode.call_count <= 20
        decode.reset_mock()
        decode.side_effect = lambda ids, **kwargs: ''.join('\ufffd' if i else 'a' for i in ids)
        with pytest.raises(ValueError, match='not prefix-stable'):
            self._encode_round(SimpleNamespace(decode=decode), [0], [1] * 4096)
        assert 0 < decode.call_count <= 5

    def test_multiturn_fallback_masks_only_merged_newlines(self):
        pieces = {198: '\n', 271: '\n\n', 248068: '<think>', 248069: '</think>'}
        tokenizer = SimpleNamespace(decode=lambda ids: ''.join(pieces[i] for i in ids))
        prompt = [1, 1, 248068]
        answer = [248069, 271, 42]
        turn = prompt + [271] + answer

        def encode(trajectory, add_generation_prompt=False):
            completed = len(trajectory['messages']) // 2
            return {'input_ids': turn * completed + (prompt + [198] if add_generation_prompt else [])}

        ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(
            tokenizer, encode, self._trajectory(['Q', 'A', 'Q', 'A']))
        assert ids == turn * 2
        assert labels == ([-100] * 4 + answer) * 2

    def test_round_fallback_masks_media_inside_assistant(self):
        trajectory = self._trajectory(['Q', 'IA'])
        ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(
            None, _round_encode_func, trajectory, media_ids=(ord('I'),))
        assert labels == [-100] * (len(ids) - 2) + [ord('A'), 12]

    @pytest.mark.parametrize('source, vision, valid', [
        ('[I]', '[III]', True),
        ('[I]', '[[III]', False),
        ('[I]', '[VVV]', False),
        ('[I]', '[III]x', False),
        ('II', 'IIIII', True),
        ('IIV', 'IVVV', False),
        ('I', 'I', True),
    ])
    def test_only_media_tokens_can_expand(self, source, vision, valid):
        from tokenizers import Tokenizer, decoders, models
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(models.BPE({c: ord(c) - 32 for c in map(chr, range(32, 127))}, []))
        backend.decoder = decoders.Fuse()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        template = ("{{ messages|length }}{% for m in messages %}{{ m.content }}{% endfor %}")
        trajectory = self._trajectory([source, 'A'] if source.startswith('[') else ['Q', source + 'A'])
        calls = []

        def encode(traj, add_generation_prompt=False):
            calls.append(add_generation_prompt)
            text = tokenizer.apply_chat_template(traj['messages'], chat_template=template, tokenize=False)
            return {'input_ids': tokenizer.encode(text.replace(source, vision))}

        def run():
            return TokenizeByRound.tokenize_with_assistant_labels(
                tokenizer, encode, trajectory, media_ids=(ord('I') - 32, ord('V') - 32), processor_template=template)

        if not valid:
            with pytest.raises(ValueError, match='not prefix-stable'):
                run()
        else:
            ids, labels, _ = run()
            assert labels == [-100] * (len(ids) - 1) + [ord('A') - 32]
            assert calls == [False]

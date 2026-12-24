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


_QWEN35_THINKING_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'assistant' %}"
    "<|im_start|>assistant\n<think>\n{{ m.get('reasoning_content', '') }}\n</think>\n\n{{ m['content'] }}<|im_end|>\n"
    "{% else %}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}"
)


class _BpeMergeTokenizer:
    """Minimal fast tokenizer stand-in that merges '\\n\\n' into a single token (271),
    reproducing Qwen3.5's '<think>\\n' (198) vs '<think>\\n\\n</think>' (271) boundary merge."""

    is_fast = True
    chat_template = _QWEN35_THINKING_TEMPLATE
    special_tokens_map: dict = {}

    _MULTI_TOKENS = (
        ('<|im_start|>', 248000),
        ('<|im_end|>', 248001),
        ('<|image_pad|>', 248002),
        ('<think>', 248068),
        ('</think>', 248069),
        ('\n\n', 271),
        ('\n', 198),
    )
    _SPECIAL_IDS = frozenset({248000, 248001, 248002, 248068, 248069})
    _ID_TO_STR = {tok_id: text for text, tok_id in _MULTI_TOKENS}

    def get_chat_template(self, chat_template=None, tools=None):
        return self.chat_template

    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        import jinja2
        return jinja2.Template(self.chat_template).render(
            messages=messages, add_generation_prompt=add_generation_prompt)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = []
        offsets = []
        i = 0
        while i < len(text):
            matched = False
            for piece, tok_id in self._MULTI_TOKENS:
                if text.startswith(piece, i):
                    ids.append(tok_id)
                    offsets.append((i, i + len(piece)))
                    i += len(piece)
                    matched = True
                    break
            if not matched:
                ids.append(ord(text[i]))
                offsets.append((i, i + 1))
                i += 1
        result = {'input_ids': ids}
        if return_offsets_mapping:
            result['offset_mapping'] = offsets
        return result

    def decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None):
        parts = []
        for tok_id in token_ids:
            if skip_special_tokens and tok_id in self._SPECIAL_IDS:
                continue
            parts.append(self._ID_TO_STR.get(tok_id, chr(tok_id)))
        return ''.join(parts)


def _expand_image_pads(ids, repeat=4):
    expanded = []
    for tok_id in ids:
        if tok_id == 248002:
            expanded.extend([248002] * repeat)
        else:
            expanded.append(tok_id)
    return expanded


class TestTokenizeByRoundBpeBoundaryMerge:

    def test_qwen35_multimodal_empty_thinking_boundary_merge(self):
        tok = _BpeMergeTokenizer()

        def encode_vlm(trajectory, add_generation_prompt=False, **kwargs):
            text = tok.apply_chat_template(trajectory['messages'], add_generation_prompt=add_generation_prompt)
            return {'input_ids': _expand_image_pads(tok(text)['input_ids'], repeat=4)}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': '<|image_pad|>describe'},
                {'role': 'assistant', 'content': 'a cat'},
            ]
        }
        full_ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(tok, encode_vlm, trajectory)
        assert full_ids.count(248002) == 4
        # Straddling '\n\n' (271) after '<think>' (248068) must be excluded; training starts at '</think>' (248069).
        think_idx = full_ids.index(248068)
        assert full_ids[think_idx + 1] == 271
        assert full_ids[think_idx + 2] == 248069
        assert labels[think_idx] == -100
        assert labels[think_idx + 1] == -100
        trained = [full_ids[i] for i, label in enumerate(labels) if label != -100]
        assert tok.decode(trained) == '</think>\n\na cat<|im_end|>\n'

    def test_qwen35_multiturn_multimodal_boundary_merges(self):
        tok = _BpeMergeTokenizer()

        def encode_vlm(trajectory, add_generation_prompt=False, **kwargs):
            text = tok.apply_chat_template(trajectory['messages'], add_generation_prompt=add_generation_prompt)
            return {'input_ids': _expand_image_pads(tok(text)['input_ids'], repeat=3)}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': '<|image_pad|>q1'},
                {'role': 'assistant', 'content': 'a1'},
                {'role': 'user', 'content': 'q2'},
                {'role': 'assistant', 'content': 'a2'},
            ]
        }
        full_ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(tok, encode_vlm, trajectory)
        trained = [full_ids[i] for i, label in enumerate(labels) if label != -100]
        assert tok.decode(trained) == '</think>\n\na1<|im_end|>\n</think>\n\na2<|im_end|>\n'

    def test_round_fallback_matches_fast_path_on_straddling_token(self):
        tok = _BpeMergeTokenizer()
        trajectory = {
            'messages': [
                {'role': 'user', 'content': 'hi'},
                {'role': 'assistant', 'content': 'ok'},
            ]
        }

        def encode_text(traj, add_generation_prompt=False, **kwargs):
            text = tok.apply_chat_template(traj['messages'], add_generation_prompt=add_generation_prompt)
            return {'input_ids': tok(text)['input_ids']}

        fast_ids, fast_labels, _ = TokenizeByRound.tokenize_with_assistant_labels(tok, encode_text, trajectory)
        # Force the round-by-round fallback by disabling is_fast while keeping decode.
        tok.is_fast = False
        round_ids, round_labels, _ = TokenizeByRound.tokenize_with_assistant_labels(tok, encode_text, trajectory)
        assert round_ids == fast_ids
        assert round_labels == fast_labels

    def test_end_boundary_straddling_token_is_excluded(self):
        tok = _BpeMergeTokenizer()
        tok.is_fast = False

        def encode_merging_end(trajectory, add_generation_prompt=False, **kwargs):
            parts = []
            for msg in trajectory['messages']:
                if msg['role'] == 'assistant':
                    parts.append('<|im_start|>assistant\n' + msg['content'] + '\n')
                else:
                    parts.append(msg['content'])
            if add_generation_prompt:
                parts.append('<|im_start|>assistant\n')
            return {'input_ids': tok(''.join(parts))['input_ids']}

        # Assistant turn ends with '\n' and next user turn starts with '\n' -> merged into 271 ('\n\n').
        trajectory = {
            'messages': [
                {'role': 'user', 'content': 'Q'},
                {'role': 'assistant', 'content': 'A'},
                {'role': 'user', 'content': '\nQ2'},
            ]
        }
        full_ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(tok, encode_merging_end, trajectory)
        assert 271 in full_ids
        assert labels[full_ids.index(271)] == -100
        trained = [full_ids[i] for i, label in enumerate(labels) if label != -100]
        assert tok.decode(trained) == 'A'

    def test_exact_multi_token_resegmentation_without_straddling(self):
        class _PairMergeTok:
            _VOCAB = {1000: 'ab'}

            def decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None):
                return ''.join(self._VOCAB.get(t, chr(t)) for t in token_ids)

        def encode_reseg(trajectory, add_generation_prompt=False, **kwargs):
            if add_generation_prompt:
                return {'input_ids': [ord('U'), ord('a'), ord('b')]}
            if len(trajectory['messages']) == 2:
                return {'input_ids': [ord('U'), 1000, ord('X'), ord('Y')]}
            return {'input_ids': [ord('U')]}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': 'U'},
                {'role': 'assistant', 'content': 'XY'},
            ]
        }
        full_ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(
            _PairMergeTok(), encode_reseg, trajectory)
        assert labels == [-100, -100, ord('X'), ord('Y')]

    def test_genuinely_non_prefix_stable_template_still_raises(self):
        tok = _BpeMergeTokenizer()
        tok.is_fast = False

        def encode_unstable(trajectory, add_generation_prompt=False, **kwargs):
            prefix = f'N={len(trajectory["messages"])}:'
            body = ''.join(m['content'] for m in trajectory['messages'])
            return {'input_ids': tok(prefix + body)['input_ids']}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': 'q'},
                {'role': 'assistant', 'content': 'a'},
            ]
        }
        with pytest.raises(ValueError, match='not prefix-stable'):
            TokenizeByRound.tokenize_with_assistant_labels(tok, encode_unstable, trajectory)

    def test_mismatch_without_tokenizer_still_raises(self):
        def encode_mismatch(trajectory, add_generation_prompt=False, **kwargs):
            if add_generation_prompt:
                return {'input_ids': [1, 2]}
            return {'input_ids': [1, 3, 4]}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': 'q'},
                {'role': 'assistant', 'content': 'a'},
            ]
        }
        with pytest.raises(ValueError, match='not prefix-stable'):
            TokenizeByRound.tokenize_with_assistant_labels(None, encode_mismatch, trajectory)

    def test_divergent_special_tokens_still_raise(self):
        tok = _BpeMergeTokenizer()
        tok.is_fast = False

        def encode_bad_vision_count(trajectory, add_generation_prompt=False, **kwargs):
            text = tok.apply_chat_template(trajectory['messages'], add_generation_prompt=add_generation_prompt)
            # Partial encode expands to 2 image pads while full encode expands to 4: not prefix-stable.
            repeat = 2 if add_generation_prompt else 4
            return {'input_ids': _expand_image_pads(tok(text)['input_ids'], repeat=repeat)}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': '<|image_pad|>q'},
                {'role': 'assistant', 'content': 'a'},
            ]
        }
        with pytest.raises(ValueError, match='not prefix-stable'):
            TokenizeByRound.tokenize_with_assistant_labels(tok, encode_bad_vision_count, trajectory)

    def test_hf_fast_tokenizer_clean_up_spaces_forwarded_via_var_kwargs(self):
        # Real HF PreTrainedTokenizerFast.decode takes (self, token_ids, skip_special_tokens=False, **kwargs)
        # without an explicit clean_up_tokenization_spaces parameter; clean_up_tokenization_spaces=False must
        # still be forwarded so Metaspace/SentencePiece tokenizers do not collapse ' .' into '.'.
        from tokenizers import Tokenizer, decoders, models
        from transformers import PreTrainedTokenizerFast

        vocab = {'▁hello': 0, '▁': 1, '▁.': 2, '▁world': 3}
        backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token='▁'))
        backend.decoder = decoders.Metaspace()
        hf_tok = PreTrainedTokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=True)

        def encode_metaspace(trajectory, add_generation_prompt=False, **kwargs):
            if add_generation_prompt:
                return {'input_ids': [0, 1]}  # 'hello '
            if len(trajectory['messages']) == 2:
                return {'input_ids': [0, 2, 3]}  # 'hello . world'
            return {'input_ids': [0]}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': 'hello'},
                {'role': 'assistant', 'content': '. world'},
            ]
        }
        full_ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(hf_tok, encode_metaspace, trajectory)
        assert full_ids == [0, 2, 3]
        assert labels == [-100, -100, 3]

    def test_var_kwargs_decode_wrapper_receives_skip_special_tokens_false(self):
        # A wrapper with `def decode(self, token_ids, **kwargs)` defaulting skip_special_tokens=True
        # must still receive skip_special_tokens=False, so mismatched special token counts fail loud.
        class _VarKwargsWrapper:
            _SPECIAL = {1: '<|image_pad|>'}
            _MAP = {1: '<|image_pad|>', 2: 'Q', 3: 'A'}

            def decode(self, token_ids, **kwargs):
                skip = kwargs.get('skip_special_tokens', True)
                return ''.join(self._MAP[t] for t in token_ids if not (skip and t in self._SPECIAL))

        def encode_bad_mm(trajectory, add_generation_prompt=False, **kwargs):
            if add_generation_prompt:
                return {'input_ids': [1, 1, 2]}
            return {'input_ids': [1, 1, 1, 1, 2, 3]}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': 'Q'},
                {'role': 'assistant', 'content': 'A'},
            ]
        }
        with pytest.raises(ValueError, match='not prefix-stable'):
            TokenizeByRound.tokenize_with_assistant_labels(_VarKwargsWrapper(), encode_bad_mm, trajectory)

    def test_multibyte_utf8_anchor_completion_at_boundary(self):
        # anchor_text is single '\ufffd' (len 1) from lead byte 0xc3, while partial_tail is 'é' (len 1)
        # after combining 0xc3 + 0xa9; equality check must not reject it by length alone.
        class _ByteTok:
            _BYTES = {1: b'\xc3', 2: b'\xa9', 3: b'\xa9!', 4: b'ok'}

            def decode(self, token_ids, **kwargs):
                return b''.join(self._BYTES[t] for t in token_ids).decode('utf-8', errors='replace')

        def encode_utf8(trajectory, add_generation_prompt=False, **kwargs):
            if add_generation_prompt:
                return {'input_ids': [1, 2]}
            if len(trajectory['messages']) == 2:
                return {'input_ids': [1, 3, 4]}
            return {'input_ids': [1]}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': 'u'},
                {'role': 'assistant', 'content': 'ok'},
            ]
        }
        full_ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(_ByteTok(), encode_utf8, trajectory)
        assert full_ids == [1, 3, 4]
        assert labels == [-100, -100, 4]

    def test_multibyte_utf8_split_across_full_tokens_and_corrupt_stream_bounded(self):
        # '中' is 3 UTF-8 bytes: e4 b8 ad. Partial has single token [10] ('中'); full splits it into [1, 2, 3] + [4].
        class _Utf8SplitTok:
            _BYTES = {1: b'\xe4', 2: b'\xb8', 3: b'\xad', 4: b'A', 10: '中'.encode(), 99: b'\xff'}

            def decode(self, token_ids, **kwargs):
                return b''.join(self._BYTES[t] for t in token_ids).decode('utf-8', errors='replace')

        tok = _Utf8SplitTok()
        assert TokenizeByRound._resolve_prefix_boundary(tok, [1, 2, 3, 4], [10]) == (3, 3)
        # Corrupt stream of invalid bytes must not scan past the 3-step continuation cap.
        assert TokenizeByRound._resolve_prefix_boundary(tok, [99] * 20, [10]) is None

    def test_lcp_zero_and_partial_longer_than_full(self):
        class _SimpleTok:
            _MAP = {1: 'a', 2: 'b', 3: 'ab', 4: 'c'}

            def decode(self, token_ids, **kwargs):
                return ''.join(self._MAP[t] for t in token_ids)

        tok = _SimpleTok()
        # lcp == 0 exact merge: [1, 2] ('ab') vs [3, 4] ('abc')
        assert TokenizeByRound._resolve_prefix_boundary(tok, [3, 4], [1, 2]) == (1, 1)
        # partial_ids longer than full_ids (lcp == len(full_ids)) must fail
        assert TokenizeByRound._resolve_prefix_boundary(tok, [1, 2], [1, 2, 4]) is None

    def test_empty_assistant_both_boundaries_on_same_straddling_token(self):
        tok = _BpeMergeTokenizer()
        tok.is_fast = False

        def encode_empty_asst(trajectory, add_generation_prompt=False, **kwargs):
            # User ends with '\n', assistant is empty, next user starts with '\n' -> single straddling 271.
            if len(trajectory['messages']) == 3:
                return {'input_ids': [ord('U'), 271, ord('V')]}
            return {'input_ids': [ord('U'), 198]}

        trajectory = {
            'messages': [
                {'role': 'user', 'content': 'U'},
                {'role': 'assistant', 'content': ''},
                {'role': 'user', 'content': 'V'},
            ]
        }
        full_ids, labels, _ = TokenizeByRound.tokenize_with_assistant_labels(tok, encode_empty_asst, trajectory)
        assert full_ids == [ord('U'), 271, ord('V')]
        assert labels == [-100, -100, -100]

    def test_long_resegmentation_uses_exponential_probe_and_binary_search(self):
        # Partial has 1 merged token ('abcdefghij'), full splits it into 10 single-char tokens + trailing straddle.
        class _LongTok:
            _MAP = {1000: 'abcdefghij', 1001: 'jX'}

            def decode(self, token_ids, **kwargs):
                return ''.join(self._MAP.get(t, chr(t)) for t in token_ids)

        tok = _LongTok()
        full_ids = [ord(c) for c in 'abcdefghi'] + [1001, ord('Y')]
        # Boundary falls inside 1001 ('jX') at index 9 -> (9, 10).
        assert TokenizeByRound._resolve_prefix_boundary(tok, full_ids, [1000]) == (9, 10)

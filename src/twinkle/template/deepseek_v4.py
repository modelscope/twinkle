# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import hashlib
import importlib.util
import json
import os
import re
import sys
import torch
from functools import lru_cache
from transformers import AutoConfig, PreTrainedTokenizerFast
from types import ModuleType
from typing import Any, Dict, List, Literal, Optional

from twinkle.hub import HubOperation
from . import deepseek_v4_encoding as bundled_encoding
from .base import Template, logger

_ENCODING_RELATIVE_PATH = os.path.join('encoding', 'encoding_dsv4.py')
_REQUIRED_ENCODING_ATTRIBUTES = (
    'dsml_token',
    'encode_messages',
    'eos_token',
    'parse_message_from_completion_text',
    'tool_calls_block_name',
)


@lru_cache(maxsize=None)
def load_deepseek_v4_encoding(model_dir: str) -> ModuleType:
    """Load the encoding implementation shipped with a DeepSeek-V4 model.

    The bundled implementation is retained as a compatibility fallback for
    older/local model directories that do not contain ``encoding/encoding_dsv4.py``.
    """
    encoding_path = os.path.join(model_dir, _ENCODING_RELATIVE_PATH)
    if not os.path.isfile(encoding_path):
        return bundled_encoding

    digest = hashlib.sha256(os.path.realpath(encoding_path).encode()).hexdigest()[:16]
    module_name = f'twinkle_deepseek_v4_encoding_{digest}'
    spec = importlib.util.spec_from_file_location(module_name, encoding_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot create an import spec for DeepSeek-V4 encoding: {encoding_path}')

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise

    missing = [name for name in _REQUIRED_ENCODING_ATTRIBUTES if not hasattr(module, name)]
    if missing:
        raise ImportError(f'DeepSeek-V4 encoding {encoding_path} is missing required attributes: {missing}')
    return module


def _flatten_block_content(content: Any, *, role: Optional[str] = None) -> Optional[str]:
    """Flatten text-only content block lists into ``str`` for DeepSeek-V4 encoding.

    DeepSeek-V4's encoding module expects ``message["content"]`` to be ``str``
    (or ``None``). Multimodal-config checkpoints cause ``Template`` to wrap
    message content into ``[{"type": "text", "text": ...}]`` blocks; flattening
    text-only lists prevents ``TypeError`` during ``merge_tool_messages``/``join``
    and prevents silent Python list-literal rendering on system/assistant turns,
    while failing fast on unsupported non-text blocks.
    """
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f'DeepSeek-V4 text-only encoding expects str, None, or a list of text blocks '
                         f'for content (role={role!r}), got {type(content).__name__}.')
    parts: List[str] = []
    for block in content:
        if not isinstance(block, dict):
            raise ValueError(f'DeepSeek-V4 text-only encoding expects dict content blocks '
                             f'(role={role!r}), got {type(block).__name__}.')
        block_type = block.get('type')
        if block_type != 'text':
            raise ValueError(f'DeepSeek-V4 text-only encoding does not support non-text content block '
                             f'type {block_type!r} (role={role!r}); only "text" blocks are supported.')
        text = block.get('text', '')
        if text is None:
            text = ''
        elif not isinstance(text, str):
            raise ValueError(f'DeepSeek-V4 text-only encoding expects str in text block '
                             f'(role={role!r}), got {type(text).__name__}.')
        parts.append(text)
    return ''.join(parts)


def _normalize_messages_for_encoding(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return copied messages with text block lists flattened for DeepSeek-V4 encoding."""
    normalized: List[Dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError(f'DeepSeek-V4 text-only encoding expects dict messages, got {type(message).__name__}.')
        msg = dict(message)
        role = msg.get('role')
        if 'content' in msg:
            msg['content'] = _flatten_block_content(msg['content'], role=role)
        if 'content_blocks' in msg:
            raw_blocks = msg.pop('content_blocks')
            if raw_blocks is not None:
                has_tool_result = isinstance(raw_blocks, list) and any(
                    isinstance(block, dict) and block.get('type') == 'tool_result' for block in raw_blocks)
                if has_tool_result:
                    validated_blocks: List[Dict[str, Any]] = []
                    for block in raw_blocks:
                        if not isinstance(block, dict):
                            raise ValueError(f'DeepSeek-V4 text-only encoding expects dict content_blocks '
                                             f'(role={role!r}), got {type(block).__name__}.')
                        block_type = block.get('type')
                        if block_type == 'text':
                            text = _flatten_block_content([block], role=role)
                            validated_blocks.append({'type': 'text', 'text': text or ''})
                        elif block_type == 'tool_result':
                            tool_block = dict(block)
                            tool_block['content'] = _flatten_block_content(tool_block.get('content', ''), role=role)
                            validated_blocks.append(tool_block)
                        else:
                            raise ValueError(f'DeepSeek-V4 text-only encoding does not support non-text content block '
                                             f'type {block_type!r} (role={role!r}); only "text" blocks are supported.')
                    msg['content_blocks'] = validated_blocks
                else:
                    flattened_blocks = _flatten_block_content(raw_blocks, role=role)
                    if not msg.get('content'):
                        msg['content'] = flattened_blocks
        normalized.append(msg)
    return normalized


def get_deepseek_v4_tokenizer(tokenizer, encoding_model_dir: Optional[str] = None):
    """Wrap a HF tokenizer with DeepSeek V4's custom chat-template encoder."""
    dsv4_tokenizer = copy.copy(tokenizer)

    added_vocab = tokenizer.get_added_vocab()
    added_vocab_size = len(added_vocab)
    tokenizer_vocab_size = tokenizer.vocab_size

    class _DeepseekV4Tokenizer(tokenizer.__class__):  # type: ignore[misc, valid-type]

        def apply_chat_template(
            self,
            messages,
            tools: Optional[List[Dict[str, Any]]] = None,
            **kwargs,
        ):
            thinking = kwargs.get('thinking', False)
            enable_thinking = kwargs.get('enable_thinking', False)
            thinking = thinking or enable_thinking
            thinking_mode = 'thinking' if thinking else 'chat'

            conversation = kwargs.get('conversation', messages)
            messages = _normalize_messages_for_encoding(conversation)
            if tools:
                messages.insert(0, {'role': 'system'})
                messages[0]['tools'] = tools

            reasoning_effort = kwargs.get('reasoning_effort')
            if reasoning_effort not in ('low', 'high', 'max'):
                reasoning_effort = None

            encoding = load_deepseek_v4_encoding(encoding_model_dir) if encoding_model_dir else bundled_encoding
            prompt_str = encoding.encode_messages(
                messages,
                thinking_mode=thinking_mode,
                drop_thinking=kwargs.get('drop_thinking', not kwargs.get('preserve_thinking', False)),
                reasoning_effort=reasoning_effort,
            )

            tokenize = kwargs.get('tokenize', True)
            return_dict = kwargs.get('return_dict', False)
            return_tensors = kwargs.get('return_tensors')

            if not tokenize:
                return {'prompt': prompt_str} if return_dict else prompt_str

            tokenizer_kwargs = {key: kwargs[key] for key in ('truncation', 'max_length') if key in kwargs}
            input_ids = self.encode(
                prompt_str,
                add_special_tokens=False,
                **tokenizer_kwargs,
            )

            if not return_dict and return_tensors is None:
                return input_ids

            attention_mask = [1] * len(input_ids)
            if return_tensors == 'pt':
                input_ids = torch.tensor([input_ids], dtype=torch.long)
                attention_mask = torch.tensor([attention_mask], dtype=torch.long)
            elif return_tensors is not None:
                raise ValueError(f'Unsupported return_tensors: {return_tensors}')

            encoded = {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
            }
            if kwargs.get('return_assistant_tokens_mask', False):
                # Fall back to round-by-round labeling in Template by omitting
                # assistant_masks support from this custom tokenizer wrapper.
                pass
            if return_dict:
                return encoded
            return encoded['input_ids']

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(''))

        def __len__(self) -> int:
            return tokenizer_vocab_size + added_vocab_size

        def get_added_vocab(self) -> Dict[str, int]:
            return added_vocab.copy()

    _DeepseekV4Tokenizer.__name__ = f'DSV4{tokenizer.__class__.__name__}'
    dsv4_tokenizer.__class__ = _DeepseekV4Tokenizer
    return dsv4_tokenizer


class DeepseekV4Template(Template):

    _encoding_model_dir: Optional[str] = None

    @property
    def _encoding(self) -> ModuleType:
        if self._encoding_model_dir is None:
            return bundled_encoding
        return load_deepseek_v4_encoding(self._encoding_model_dir)

    @property
    def _tool_calls_start(self) -> str:
        return f'<{self._encoding.dsml_token}{self._encoding.tool_calls_block_name}>'

    @property
    def _tool_calls_end(self) -> str:
        return f'</{self._encoding.dsml_token}{self._encoding.tool_calls_block_name}>'

    @property
    def tool_call_stop(self) -> Optional[str]:
        # DSML closes the block, not each call inside it, so this bounds a reply
        # to one block rather than to one call -- the nearest stop the format has.
        return self._tool_calls_end

    def __init__(
        self,
        model_id: str,
        use_chat_template: bool = True,
        max_length: Optional[int] = None,
        truncation_strategy: Literal['raise', 'left', 'right', 'split', 'delete'] = 'raise',
        default_system: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        *,
        processor=None,
        media_types=None,
        preserve_thinking=None,
        padding_side='right',
        **kwargs,
    ):
        self.model_id = model_id
        model_id = HubOperation.download_model(model_id, ignore_model=True)
        self._encoding_model_dir = model_id
        # Load eagerly so an invalid model-provided encoding fails during initialization.
        load_deepseek_v4_encoding(model_id)
        self._processor_kwargs = dict(kwargs)
        base_tokenizer = processor or PreTrainedTokenizerFast.from_pretrained(model_id, **kwargs)
        self.processor = get_deepseek_v4_tokenizer(base_tokenizer, model_id)
        self.config = AutoConfig.from_pretrained(model_id, **kwargs)

        self._init_common(
            model_id=self.model_id,
            max_length=max_length,
            truncation_strategy=truncation_strategy,
            use_chat_template=use_chat_template,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            media_types=media_types,
            padding_side=padding_side)
        self.default_system = default_system
        logger.info(f'default_system: {self.default_system!r}')
        logger.info(f'max_length: {self.max_length}')
        self._test_support_assistant_tokens_mask()
        # pre_pipeline_names / post_pipeline_names inherit from Template (class-level).

    def _prepare_chat_template(self, trajectory, **kwargs):
        messages, kwargs = super()._prepare_chat_template(trajectory, **kwargs)
        return _normalize_messages_for_encoding(messages), kwargs

    def parse(self, decoded: str) -> List[Dict[str, Any]]:
        text = decoded or ''
        if self._tool_calls_start not in text:
            return []

        parse_text = re.sub(
            r'\s*' + re.escape(self._tool_calls_start),
            '\n\n' + self._tool_calls_start,
            text,
            count=1,
        )
        if self._encoding.eos_token not in parse_text:
            parse_text += self._encoding.eos_token

        for thinking_mode in ('chat', 'thinking'):
            try:
                message = self._encoding.parse_message_from_completion_text(parse_text, thinking_mode=thinking_mode)
            except (AssertionError, ValueError):
                continue
            tool_calls = message.get('tool_calls', []) or []
            for tool_call in tool_calls:
                function = tool_call.get('function', {})
                arguments = function.get('arguments')
                if isinstance(arguments, str):
                    try:
                        function['arguments'] = json.loads(arguments) if arguments.strip() else {}
                    except json.JSONDecodeError:
                        function['arguments'] = {}
            return tool_calls

        return []

    def clean(self, decoded: str) -> str:
        text = decoded or ''
        while True:
            start = text.find(self._tool_calls_start)
            if start < 0:
                return text.rstrip()

            end = text.find(
                self._tool_calls_end,
                start + len(self._tool_calls_start),
            )
            if end < 0:
                text = text[:start]
                continue

            end += len(self._tool_calls_end)
            text = text[:start] + text[end:]

    def parse_tool_call(self, decoded: str) -> List[Dict[str, Any]]:
        """Prefer DeepSeek's DSML tool-call format; fall back to ToolCallRegistry parsers."""
        text = decoded or ''
        if self._tool_calls_start in text:
            result = self.parse(text)
            if result:
                return result
        return super().parse_tool_call(decoded)

    def clean_tool_call(self, decoded: str) -> str:
        """Prefer DeepSeek's DSML tool-call format; fall back to ToolCallRegistry parsers."""
        text = decoded or ''
        if self._tool_calls_start in text:
            return self.clean(text)
        return super().clean_tool_call(decoded)

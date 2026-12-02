# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tests for the Qwen3.5-family template registration and encode consistency.

Two layers:

  - ``TestModelTemplateMapping`` is a pure unit test over
    ``MODEL_TEMPLATE_MAPPING``; no model files needed, always runs.
  - ``TestEncodeMatchesApplyChatTemplate`` asserts that
    ``Template.encode()`` reproduces ``processor.apply_chat_template()``
    byte-for-byte. It is parametrized over whichever Qwen3.5-family models
    are present locally (Qwen3.5 / Qwen3.6 / Qwen3.8 all report
    ``model_type: qwen3_5*``), and skips when none are available.

Why the consistency layer matters: ``encode`` routes through
``apply_chat_template`` but first applies ``_to_standard_reasoning_content``
(inline ``<think>`` -> ``reasoning_content`` field) and the Qwen3 template
patches. Any of those can silently desynchronize the rendered text from the
token stream, which breaks multi-turn rollout bridge alignment. Qwen3.8 makes
this concrete: it dropped the template's inline ``</think>`` parsing and
flipped the ``preserve_thinking`` default to true, so feeding raw inline
thinking straight to ``apply_chat_template`` yields a doubly-nested
``<think>`` block. ``test_inline_thinking_is_normalized_not_double_wrapped``
pins down that twinkle's normalization prevents exactly that.

Point the tests at specific checkouts with
``TWINKLE_TEST_QWEN35_MODEL_DIRS=/path/a:/path/b``.
"""
import json
import os
import pytest
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np

import twinkle
from twinkle.data_format import Message, Trajectory
from twinkle.template.mapping import DEFAULT_TEMPLATE, get_template_for_model

twinkle.initialize(mode='local')

_QWEN3_5_TEMPLATE = 'Qwen3_5Template'

# ---------------------------------------------------------------------------
# Part A: model name -> template mapping (no model files required)
# ---------------------------------------------------------------------------


class TestModelTemplateMapping:
    """Qwen3.5 / 3.6 / 3.8 share one architecture, hence one template."""

    @pytest.mark.parametrize(
        'model_name',
        [
            'Qwen3.5-4B',
            'Qwen3.5-35B-A3B',
            'ms://Qwen/Qwen3.5-9B',
            'Qwen3.6-27B',
            'Qwen3.6-35B-A3B',
            'ms://Qwen/Qwen3.6-27B',
            # Qwen3.8 ships under a preview org and carries a date suffix;
            # both must still resolve through the 'Qwen3.8' substring.
            'Qwen3.8-27B',
            'Qwen3.8-27B-0811',
            'QM-preview/Qwen3.8-27B-0811',
            'ms://QM-preview/Qwen3.8-27B-0811',
        ],
    )
    def test_qwen3_5_family_maps_to_qwen3_5_template(self, model_name):
        assert get_template_for_model(model_name) == _QWEN3_5_TEMPLATE

    @pytest.mark.parametrize('model_name', [
        'Qwen2.5-7B-Instruct',
        'Qwen3-8B',
        'llama-3-8b',
        '',
    ])
    def test_non_family_models_fall_back_to_default(self, model_name):
        assert get_template_for_model(model_name) == DEFAULT_TEMPLATE

    @pytest.mark.parametrize('model_name',
                             ['DeepSeek-V4-Flash', 'deepseek-v4-flash', 'ms://org/Deepseek-V4-Flash'])
    def test_deepseek_v4_maps_to_its_template(self, model_name):
        assert get_template_for_model(model_name) == 'DeepseekV4Template'

    def test_qwen3_8_is_registered(self):
        """Regression guard: Qwen3.8 must not silently fall back to Template.

        Without the mapping entry the default template renders a different
        prompt, which is a near-invisible training bug.
        """
        assert get_template_for_model('Qwen3.8-27B-0811') != DEFAULT_TEMPLATE


# ---------------------------------------------------------------------------
# Local model discovery
# ---------------------------------------------------------------------------


def _config_dir(root: Path) -> Path:
    """Resolve a model root to the directory holding config.json."""
    if (root / 'config.json').is_file():
        return root
    for candidate in sorted(root.glob('snapshots/*')):
        if (candidate / 'config.json').is_file():
            return candidate
    return root


def _is_usable(cfg_dir: Path) -> bool:
    """Require a Qwen3.5-family config *and* a chat template to render with."""
    cfg_path = cfg_dir / 'config.json'
    if not cfg_path.is_file():
        return False
    try:
        model_type = json.loads(cfg_path.read_text()).get('model_type', '')
    except (json.JSONDecodeError, OSError):
        return False
    if not str(model_type).startswith('qwen3_5'):
        return False
    if (cfg_dir / 'chat_template.jinja').is_file():
        return True
    tok_cfg = cfg_dir / 'tokenizer_config.json'
    try:
        return bool(json.loads(tok_cfg.read_text()).get('chat_template'))
    except (json.JSONDecodeError, OSError):
        return False


def _cache_roots() -> List[Path]:
    """Candidate ModelScope cache roots, covering both on-disk layouts.

    ``MODELSCOPE_CACHE`` may or may not already include the ``hub`` segment,
    and models live under ``<root>/models``, so probe each combination.
    """
    bases = []
    env_cache = os.getenv('MODELSCOPE_CACHE')
    if env_cache:
        bases.append(Path(env_cache))
    bases += [Path.home() / '.cache' / 'modelscope', Path('/root/.cache/modelscope')]

    roots, seen = [], set()
    for base in bases:
        for models_dir in (base / 'models', base / 'hub' / 'models'):
            resolved = str(models_dir)
            if resolved not in seen and models_dir.is_dir():
                seen.add(resolved)
                roots.append(models_dir)
    return roots


# Official releases only: finetuned derivatives share the base template and
# would just slow the suite down. The 3.8 preview carries a date suffix, so
# match on the family prefix rather than pinning exact names.
_OFFICIAL_DIR = re.compile(r'^(Qwen|QM-preview)--Qwen3\.[568](-|$)')


def _discover_models() -> List[Tuple[str, str]]:
    """Return ``(label, path)`` for every local Qwen3.5-family model."""
    override = os.getenv('TWINKLE_TEST_QWEN35_MODEL_DIRS')
    if override:
        roots = [Path(p) for p in override.split(':') if p]
    else:
        roots = [p for models_dir in _cache_roots() for p in models_dir.iterdir() if _OFFICIAL_DIR.match(p.name)]

    found, seen = [], set()
    for root in sorted(roots, key=lambda p: p.name):
        cfg_dir = _config_dir(root)
        if root.name not in seen and _is_usable(cfg_dir):
            seen.add(root.name)
            found.append((root.name, str(cfg_dir)))
    return found


_MODELS = _discover_models()
_MODEL_IDS = [label for label, _ in _MODELS]

requires_model = pytest.mark.skipif(
    not _MODELS,
    reason='No local Qwen3.5-family model found; set TWINKLE_TEST_QWEN35_MODEL_DIRS to run',
)


@pytest.fixture(scope='module', params=[path for _, path in _MODELS], ids=_MODEL_IDS)
def template(request):
    """A Qwen3_5Template bound to a local checkout (tokenizer/processor only)."""
    from twinkle.template import Qwen3_5Template
    try:
        return Qwen3_5Template(model_id=request.param, max_length=8192)
    except Exception as e:  # noqa: BLE001 - environment issue, not a test failure
        pytest.skip(f'Failed to build template for {request.param}: {e}')


def _skip_without_chat_template(template) -> None:
    """Skip a model whose processor carries no chat template.

    A Base release ships no conversational format, so ``Template.encode`` reaches
    ``apply_chat_template`` and raises instead of returning ids. There is then no reference to match
    and nothing to assert about alignment either, so the model is skipped rather than filtered out of
    discovery -- the parts of this file that do not encode messages still cover it. The processor is
    the object ``Template._apply_chat_template`` calls, so it is the only one whose template matters:
    a tokenizer can carry one while the processor does not.
    """
    if getattr(template.processor, 'chat_template', None) is None:
        pytest.skip('this release carries no chat template (a Base checkpoint), so encode() '
                    'has no reference to match against')


@requires_model
@pytest.mark.parametrize('add_vision_id', [False, True])
def test_video_prompt_preserves_timestamps_and_projects_one_vllm_placeholder(template, monkeypatch, add_vision_id):
    import torch

    from twinkle.template.qwen3_5_vl import _PreparedVideo

    _skip_without_chat_template(template)
    if not hasattr(template.processor, 'video_processor'):
        pytest.skip('the processor does not accept video')
    frames = torch.zeros((4, 3, 128, 128), dtype=torch.uint8)
    metadata = {'fps': 1.0, 'total_num_frames': 8, 'frames_indices': [0, 2, 4, 6]}
    monkeypatch.setattr(template, '_fetch_video', lambda _: _PreparedVideo(frames, metadata))
    trajectory = {'chat_template_kwargs': {'add_vision_id': add_vision_id}, 'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Describe the video.'}, {'type': 'video', 'video': 'example.mp4'}]}]}

    encoded = template.encode_prompt(trajectory)
    engine_ids = encoded['engine_input_ids']
    video_token = template.config.video_token_id
    vision_start = template.config.vision_start_token_id
    vision_end = template.config.vision_end_token_id
    placeholder_start = engine_ids.index(video_token) - 1
    assert engine_ids[placeholder_start:placeholder_start + 3] == [vision_start, video_token, vision_end]
    assert engine_ids.count(video_token) == 1

    num_frames, height, width = encoded['video_grid_thw'][0].tolist()
    assert num_frames == 2
    frame_tokens = [vision_start, *([video_token] * (height * width // template.merge_size**2)), vision_end]
    expanded = []
    for timestamp in ('<1.0 seconds>', '<5.0 seconds>'):
        # vLLM tokenizes each timestamp separately and substitutes the video block in token space.
        expanded.extend(template.tokenizer.encode(timestamp, add_special_tokens=False))
        expanded.extend(frame_tokens)
    assert list(encoded['input_ids']) == engine_ids[:placeholder_start] + expanded + engine_ids[placeholder_start + 3:]

    engine_frames, engine_metadata = template._prepare_video_for_vllm('example.mp4')
    assert engine_frames.shape == (4, 128, 128, 3)
    assert engine_metadata == {**metadata, 'do_sample_frames': False}
    assert encoded['messages'] == trajectory['messages']


@requires_model
@pytest.mark.parametrize('strategy', ['left', 'right'])
def test_video_prompt_truncation_keeps_media_and_slices_the_same_prefix(template, monkeypatch, strategy):
    import torch

    from twinkle.template.contract import MaxLengthError, MediaBundle
    from twinkle.template.qwen3_5_vl import _PreparedVideo

    _skip_without_chat_template(template)
    if not hasattr(template.processor, 'video_processor'):
        pytest.skip('the processor does not accept video')
    frames = torch.zeros((4, 3, 128, 128), dtype=torch.uint8)
    metadata = {'fps': 1.0, 'total_num_frames': 8, 'frames_indices': [0, 2, 4, 6]}
    monkeypatch.setattr(template, '_fetch_video', lambda _: _PreparedVideo(frames, metadata))
    trajectory = {'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Describe this. ' * 20},
        {'type': 'video', 'video': 'example.mp4'},
        {'type': 'text', 'text': 'Answer briefly. ' * 20},
    ]}]}
    full = template.encode_prompt(trajectory)
    clipped = template.replace(max_length=len(full['input_ids']) - 7, truncation_strategy=strategy)
    prompt = clipped.encode_prompt(trajectory)

    keep = slice(7, None) if strategy == 'left' else slice(None, -7)
    assert prompt['input_ids'] == full['input_ids'][keep]
    assert prompt['engine_input_ids'] == full['engine_input_ids'][keep]
    assert MediaBundle.from_sources(prompt).videos == ('example.mp4',)
    too_short = template.replace(max_length=1, truncation_strategy=strategy)
    with pytest.raises(MaxLengthError, match='would change its visual token sequence'):
        too_short.encode_prompt(trajectory)


@requires_model
def test_vllm_image_payload_uses_same_resize_as_training_prompt(template, tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    from twinkle.sampler.vllm_sampler.vllm_sampler import vLLMSampler

    _skip_without_chat_template(template)
    if not hasattr(template.processor, 'image_processor'):
        pytest.skip('the processor does not accept images')
    path = tmp_path / 'text.png'
    Image.new('RGB', (90, 38)).save(path)
    trajectory = {'messages': [{'role': 'user', 'content': [{'type': 'image', 'image': str(path)}]}]}

    prompt = template.encode_prompt(trajectory)
    payload = vLLMSampler._extract_multi_modal_data(SimpleNamespace(template=template), trajectory)
    assert payload['image'][0].size == template.preprocess_image(str(path)).size
    engine_grid = template.processor.image_processor(images=payload['image'], return_tensors='pt')['image_grid_thw']
    assert engine_grid.tolist() == prompt['image_grid_thw'].tolist()


# ---------------------------------------------------------------------------
# Part B: encode() must reproduce apply_chat_template() byte-for-byte
# ---------------------------------------------------------------------------

_PLAIN_CASES = {
    'single_turn': [
        {
            'role': 'user',
            'content': 'What is 1+1?'
        },
        {
            'role': 'assistant',
            'content': '2'
        },
    ],
    'multi_turn': [
        {
            'role': 'user',
            'content': 'a'
        },
        {
            'role': 'assistant',
            'content': 'b'
        },
        {
            'role': 'user',
            'content': 'c'
        },
        {
            'role': 'assistant',
            'content': 'd'
        },
    ],
    'with_system': [
        {
            'role': 'system',
            'content': 'You are a helpful assistant.'
        },
        {
            'role': 'user',
            'content': 'hi'
        },
        {
            'role': 'assistant',
            'content': 'ok'
        },
    ],
    'reasoning_content_field': [
        {
            'role': 'user',
            'content': 'hi'
        },
        {
            'role': 'assistant',
            'content': 'ok',
            'reasoning_content': 'let me think'
        },
    ],
    'unicode_and_code': [
        {
            'role': 'user',
            'content': '用 Python 写平方函数，你好世界！'
        },
        {
            'role': 'assistant',
            'content': '```python\ndef f(x):\n    return x**2\n```'
        },
    ],
}

_TOOLS = [{
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'description': 'Get the weather for a city.',
        'parameters': {
            'type': 'object',
            'properties': {
                'city': {
                    'type': 'string'
                }
            },
            'required': ['city'],
        },
    },
}]


@requires_model
class TestEncodeMatchesApplyChatTemplate:
    """``decode(encode(traj)) == apply_chat_template(messages)``."""

    @staticmethod
    def _encoded_text(template, trajectory, **kwargs) -> str:
        _skip_without_chat_template(template)
        encoded = template.encode(trajectory, **kwargs)
        return template.tokenizer.decode(encoded['input_ids'])

    @staticmethod
    def _reference_text(template, messages, tools=None, add_generation_prompt=False) -> str:
        """Mirror the kwargs ``Template._apply_chat_template`` passes through.

        Since 8314e88d ``enable_thinking`` is only forwarded when the caller set it
        explicitly (``_explicit_enable_thinking``); otherwise the checkpoint's own
        chat-template default applies, so the reference must not force the class default.
        ``_encode_one`` also defaults ``preserve_thinking`` to the labelled intent
        (True for training encodes, False for generation-prompt encodes), which keeps
        history think blocks in the rendered training text.
        """
        kwargs = {}
        if template._explicit_enable_thinking:
            kwargs['enable_thinking'] = template.enable_thinking
        kwargs['preserve_thinking'] = (template.preserve_thinking
                                       if template.preserve_thinking is not None else not add_generation_prompt)
        return template.processor.apply_chat_template(
            messages,
            tools=list(tools or []),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    @pytest.mark.parametrize('case', sorted(_PLAIN_CASES), ids=sorted(_PLAIN_CASES))
    def test_encode_matches_reference(self, template, case):
        messages = _PLAIN_CASES[case]
        trajectory = Trajectory(messages=[Message(**m) for m in messages])
        assert self._encoded_text(template, trajectory) == self._reference_text(template, messages)

    def test_encode_matches_reference_with_generation_prompt(self, template):
        messages = [{'role': 'user', 'content': 'What is 1+1?'}]
        trajectory = Trajectory(messages=[Message(**m) for m in messages])
        got = self._encoded_text(template, trajectory, add_generation_prompt=True)
        expected = self._reference_text(template, messages, add_generation_prompt=True)
        assert got == expected

    def test_encode_matches_reference_with_tools(self, template):
        messages = [
            {
                'role': 'user',
                'content': 'Weather in Beijing?'
            },
            {
                'role': 'assistant',
                'content': 'Let me check.'
            },
        ]
        trajectory = Trajectory(messages=[Message(**m) for m in messages], tools=_TOOLS)
        got = self._encoded_text(template, trajectory)
        expected = self._reference_text(template, messages, tools=_TOOLS)
        assert got == expected

    def test_inline_thinking_is_normalized_not_double_wrapped(self, template):
        """Inline ``<think>`` must be hoisted into ``reasoning_content``.

        On Qwen3.8 the template no longer parses inline ``</think>`` itself, so
        passing raw inline thinking to ``apply_chat_template`` produces a
        doubly-nested ``<think>`` block. ``encode`` must instead match the
        explicitly-normalized message list.
        """
        inline = [
            {
                'role': 'user',
                'content': 'hi'
            },
            {
                'role': 'assistant',
                'content': '<think>\nreason step\n</think>\n\nanswer'
            },
        ]
        normalized = [
            {
                'role': 'user',
                'content': 'hi'
            },
            {
                'role': 'assistant',
                'content': 'answer',
                'reasoning_content': 'reason step'
            },
        ]
        trajectory = Trajectory(messages=[Message(**m) for m in inline])
        got = self._encoded_text(template, trajectory)

        assert got == self._reference_text(template, normalized)
        # The exact corruption this guards against.
        assert '<think>\n\n</think>\n\n<think>' not in got
        assert got.count('<think>') == got.count('</think>')

    def test_labels_align_with_input_ids(self, template):
        """Sanity: the assistant span is supervised, the prompt span is not."""
        _skip_without_chat_template(template)
        trajectory = Trajectory(messages=[Message(**m) for m in _PLAIN_CASES['single_turn']])
        encoded = template.encode(trajectory)
        assert len(encoded['labels']) == len(encoded['input_ids'])
        # 8314e88d normalize_token_fields: encode returns plain lists, not ndarrays.
        labels = np.asarray(encoded['labels'])
        assert (labels == -100).sum() > 0
        assert (labels != -100).sum() > 0

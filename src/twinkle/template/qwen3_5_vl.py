import inspect
import os
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Optional, Union

import numpy as np
import torch
from PIL import Image

from twinkle import remote_class, requires
from twinkle.data_format import InputFeature
from twinkle.template.base import ImageInput, Template, VideoInput
from twinkle.template.contract import MaxLengthError, MediaBundle
from twinkle.template.tools import HermesQwenParser
from twinkle.template.utils import get_inputs_embeds_hf
from twinkle.utils import load_mm_file

_ROPE_INDEX_CACHE: dict[str, Callable] = {}


@dataclass(frozen=True)
class _PreparedVideo:
    frames: torch.Tensor
    metadata: dict[str, Any]


@contextmanager
def _as_local_video_path(video: str):
    """Yield a path ``qwen_vl_utils.fetch_video`` can read, materializing base64 to a temp file.

    The video reader backends (torchvision / decord / torchcodec) all document support for local
    paths, ``file://`` and ``http(s)://`` -- but not base64, which ``fetch_image`` does accept. So
    only base64 needs handling here; everything else is passed through untouched.

    A temp file (rather than the ``BytesIO`` that ``load_mm_file`` returns) is required because
    ``fetch_video`` dispatches on ``isinstance(ele['video'], str)`` and treats any non-str as a list
    of frames.
    """
    if not (isinstance(video, str) and video.strip().startswith("data:")):
        yield video
        return
    data = load_mm_file(video)
    payload = data.getvalue() if isinstance(data, BytesIO) else data
    # Suffix-less is fine: all three backends sniff the container rather than trust the extension.
    tmp = tempfile.NamedTemporaryFile(prefix="twinkle_video_", delete=False)
    try:
        tmp.write(payload)
        tmp.close()
        yield tmp.name
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def _build_rope_index_func(config) -> Callable:
    arch = config.architectures[0]
    fn = _ROPE_INDEX_CACHE.get(arch)
    if fn is not None:
        return fn
    import transformers

    with torch.device("meta"):
        model_cls = getattr(transformers, arch)
        dummy_model = model_cls(config)
    for _, sub_module in dummy_model.named_modules():
        if hasattr(sub_module, "get_rope_index"):
            _ROPE_INDEX_CACHE[arch] = sub_module.get_rope_index
            return sub_module.get_rope_index
    raise NotImplementedError(f"Module {dummy_model.__class__.__name__} has no get_rope_index method!")


@remote_class()
class Qwen3_5Template(Template):
    """Processor for Qwen VL series."""

    media_types = frozenset({"image", "video"})

    def __init__(
        self,
        *args,
        image_min_pixels: int | None = None,
        image_max_pixels: int | None = None,
        video_min_pixels: int | None = None,
        video_max_pixels: int | None = None,
        video_total_pixels: int | None = None,
        fps: float | None = None,
        video_min_frames: int | None = None,
        video_max_frames: int | None = None,
        nframes: int | None = None,
        **kwargs,
    ):
        """Qwen-VL template.

        The media arguments tune ``qwen_vl_utils`` preprocessing (resolution budget and video frame
        sampling). They are forwarded per call inside the element dict that ``fetch_image`` /
        ``fetch_video`` accept, so each template instance keeps its own settings -- unlike writing
        the ``vision_process`` module globals, which every instance in the process would share.
        Leaving one as ``None`` defers to the ``qwen_vl_utils`` default.

        Args:
            image_min_pixels / image_max_pixels: per-image resolution budget, in pixels.
            video_min_pixels / video_max_pixels: per-frame resolution budget, in pixels.
            video_total_pixels: budget across all sampled frames of one video.
            fps: frame sampling rate. Mutually exclusive with ``nframes``.
            video_min_frames / video_max_frames: clamp the frame count ``fps`` produces.
            nframes: exact frame count to sample. Mutually exclusive with ``fps``.
        """
        assert fps is None or nframes is None, "Pass either `fps` or `nframes`, not both."
        super().__init__(*args, **kwargs)
        # Only non-None entries, so absent keys fall through to the qwen_vl_utils defaults.
        self._image_kwargs = {
            k: v
            for k, v in {
                "min_pixels": image_min_pixels,
                "max_pixels": image_max_pixels,
            }.items()
            if v is not None
        }
        self._video_kwargs = {
            k: v
            for k, v in {
                "min_pixels": video_min_pixels,
                "max_pixels": video_max_pixels,
                "total_pixels": video_total_pixels,
                "fps": fps,
                "min_frames": video_min_frames,
                "max_frames": video_max_frames,
                "nframes": nframes,
            }.items()
            if v is not None
        }
        # Fix upstream Qwen3 chat_template parse bugs (orphan </think> handling).
        # Deferred import to avoid cycles; idempotent across Ray actor re-init.
        from twinkle.patch import apply_patch
        from twinkle.patch.qwen3_chat_template import Qwen3AllowToolTailTemplate, Qwen3ChatTemplate

        apply_patch(self.tokenizer, Qwen3ChatTemplate)
        # Allow ScoreFilter to render multi-turn agent prefixes ending in `tool`.
        apply_patch(self.tokenizer, Qwen3AllowToolTailTemplate)
        # Qwen3VLProcessor carries its own chat_template; _apply_chat_template
        # routes through self.processor, so the patch must be applied there too.
        if self.processor is not self.tokenizer:
            apply_patch(self.processor, Qwen3ChatTemplate)
            apply_patch(self.processor, Qwen3AllowToolTailTemplate)
        # Patches above may alter chat_template behavior — re-probe assistant_masks
        # support so `_template_support_assistant_tokens_mask` reflects the patched template.
        self._test_support_assistant_tokens_mask()
        self._patch_size: int | None = None
        self._merge_size: int | None = None
        self._init_vision_config()

    @property
    def placeholder_tokens(self):
        media = tuple(value for kind in ('image', 'video', 'audio')
                      if (value := getattr(self.processor, f'{kind}_token_id', None)) is not None)
        boundaries = tuple(value for name in ('vision_start_token_id', 'vision_end_token_id')
                           if (value := getattr(self.config, name, None)) is not None)
        return media + boundaries

    @property
    def tool_call_stop(self) -> str | None:
        # Qwen writes Hermes markup, which closes every call, so stopping here
        # leaves exactly one in the reply.
        return HermesQwenParser.close_marker

    @property
    def rope_index_func(self) -> Callable:
        """Lazily resolve the rope-index function via a module-level cache.

        Kept off ``self`` so the template's ``__dict__`` stays free of
        ``nn.Module`` state, which in turn keeps ``dill.dumps(template)``
        deterministic for HF datasets fingerprinting.
        """
        return _build_rope_index_func(self.config)

    def _init_vision_config(self):
        """Initialize vision config from processor."""
        if hasattr(self.processor, "image_processor"):
            ip = self.processor.image_processor
            self._patch_size = getattr(ip, "patch_size", 16)
            self._merge_size = getattr(ip, "merge_size", 2)

    @property
    def patch_size(self) -> int:
        """Vision transformer patch size."""
        return self._patch_size or 16

    @property
    def merge_size(self) -> int:
        """Spatial merge size for vision tokens."""
        return self._merge_size or 2

    def preprocess_image(self, image: ImageInput) -> Image.Image:
        requires("qwen_vl_utils")
        from qwen_vl_utils.vision_process import fetch_image

        image = super().preprocess_image(image)
        if isinstance(image, str):
            image_input = {"image": image}
        elif isinstance(image, Image.Image):
            image_input = {"image": image}
        else:
            # Fallback to base class for tensor inputs
            return super().preprocess_image(image)

        # Use qwen_vl_utils with correct patch_size
        image_input.update(self._image_kwargs)
        return fetch_image(image_input, image_patch_size=self.patch_size)

    def _prepare_image_for_vllm(self, image):
        return self.preprocess_image(image)

    def _fetch_video(self, video: str) -> _PreparedVideo:
        requires("qwen_vl_utils")
        from qwen_vl_utils.vision_process import fetch_video

        with _as_local_video_path(video) as video_path:
            frames, metadata = fetch_video({"video": video_path, **self._video_kwargs},
                                           image_patch_size=self.patch_size, return_video_metadata=True)
        return _PreparedVideo(frames=frames.to(torch.uint8), metadata=metadata)

    def preprocess_video(self, video: VideoInput) -> list[Image.Image] | torch.Tensor:
        if isinstance(video, str):
            return self._fetch_video(video).frames.float()
        if isinstance(video, list):
            return [self.preprocess_image(frame) for frame in video]
        return super().preprocess_video(video)

    def _prepare_video_for_template(self, video):
        return self._fetch_video(video) if isinstance(video, str) else self.preprocess_video(video)

    def _prepare_videos_for_template(self, videos):
        return [self._prepare_video_for_template(video) for video in videos]

    def _prepare_video_for_vllm(self, video):
        if not isinstance(video, str):
            return video
        prepared = self._fetch_video(video)
        return prepared.frames.permute(0, 2, 3, 1).contiguous().numpy(), {
            **prepared.metadata, 'do_sample_frames': False,
        }

    def _prepare_chat_template(self, trajectory, **kwargs):
        messages, options = super()._prepare_chat_template(trajectory, **kwargs)
        template = self.processor.chat_template
        if isinstance(template, str) and 'preserve_thinking' not in template:
            # Transformers replaces processor_kwargs when a templating option leaks into **kwargs.
            options.pop('preserve_thinking', None)
        return messages, options

    def _apply_chat_template(self, trajectory, add_generation_prompt=False, **kwargs):
        messages = []
        metadata = []
        for message in trajectory['messages']:
            content = message.get('content')
            if not isinstance(content, list):
                messages.append(message)
                continue
            blocks = []
            for block in content:
                if isinstance(block, dict) and block.get('type') == 'video':
                    key = next((name for name in ('video', 'url', 'path') if block.get(name) is not None), None)
                    if key is not None:
                        video = block[key]
                        if isinstance(video, _PreparedVideo):
                            metadata.append(video.metadata)
                            block = {**block, key: video.frames}
                        else:
                            metadata.append({})
                blocks.append(block)
            messages.append({**message, 'content': blocks})
        if not metadata:
            return super()._apply_chat_template(trajectory, add_generation_prompt, **kwargs)
        if all(metadata):
            # The frames already match the source timestamps. Letting Transformers sample them
            # again would give the training and vLLM prompts different temporal grids.
            kwargs['processor_kwargs'] = {**kwargs.get('processor_kwargs', {}), 'video_metadata': metadata,
                                          'do_sample_frames': False}
        # Transformers tokenizes the expanded text as a whole, while vLLM inserts timestamp
        # tokens at the vision block. A newline keeps the preceding text out of the first timestamp token.
        chat_template = kwargs.get('chat_template') or self.processor.chat_template
        video_placeholder = '<|vision_start|><|video_pad|><|vision_end|>'
        if isinstance(chat_template, str) and video_placeholder in chat_template:
            kwargs['chat_template'] = chat_template.replace(video_placeholder, r'\n' + video_placeholder)
        return super()._apply_chat_template({**trajectory, 'messages': messages}, add_generation_prompt, **kwargs)

    def _engine_prompt_ids(self, input_ids, trajectory, *, engine, add_generation_prompt, options,
                           original_ids=None, kept_indices=None):
        if engine != 'vllm' or not self.use_chat_template or not MediaBundle.from_sources(trajectory).videos:
            return super()._engine_prompt_ids(input_ids, trajectory, engine=engine,
                                              add_generation_prompt=add_generation_prompt, options=options)
        # Qwen renders timestamps and a vision block per temporal patch when it expands a video.
        # vLLM expects the original single placeholder and renders that entire sequence itself.
        render_options = {**options, 'tokenize': False}
        prompt = self._apply_chat_template(trajectory, add_generation_prompt, **render_options)
        engine_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if kept_indices is None:
            return engine_ids

        start, stop = kept_indices[0], kept_indices[-1] + 1
        dropped_suffix = len(original_ids) - stop
        engine_stop = len(engine_ids) - dropped_suffix
        prefix, suffix = engine_ids[:start], engine_ids[engine_stop:]
        # Only trim shared text tokens. Internal cuts or changes to a vision span would shift the
        # expanded training prefix relative to the sequence that vLLM actually samples.
        vision_markers = {self.config.vision_start_token_id, self.config.vision_end_token_id}
        if (len(kept_indices) != stop - start or engine_stop <= start
                or prefix != original_ids[:start] or suffix != original_ids[stop:]
                or vision_markers.intersection(prefix + suffix)):
            raise MaxLengthError('Qwen video prompt truncation would change its visual token sequence')
        return engine_ids[start:engine_stop]

    def _post_encode(self, model, inputs: dict[str, Any]) -> dict[str, Any]:
        input_ids = inputs["input_ids"]
        from peft import PeftModel

        if isinstance(model, PeftModel):
            base_model = model.model
        else:
            base_model = model
        if hasattr(base_model.model, "embed_tokens"):
            inputs_embeds = base_model.model.embed_tokens(input_ids)
        else:
            inputs_embeds = base_model.model.language_model.embed_tokens(input_ids)
        inputs_embeds = get_inputs_embeds_hf(
            inputs_embeds, inputs, base_model.model.visual, self.processor, model.config
        )
        return {"inputs_embeds": inputs_embeds}

    @staticmethod
    def to_tensor(_input):
        import torch

        for key in list(_input.keys()):
            value = _input[key]
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value)
            elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], (int, float, np.number)):
                value = torch.tensor(value)
            _input[key] = value
        return _input

    def set_mm_position_ids(self, input_feature: InputFeature):
        kwargs = {}
        input_feature = copy(input_feature)
        input_feature = self.to_tensor(input_feature)
        attention_mask = input_feature.get("attention_mask").unsqueeze(0)
        input_ids = input_feature["input_ids"].unsqueeze(0)
        image_grid_thw = input_feature.get("image_grid_thw")
        video_grid_thw = input_feature.get("video_grid_thw")
        has_image_grid = image_grid_thw is not None and (torch.is_tensor(image_grid_thw) and image_grid_thw.numel() > 0)
        has_video_grid = video_grid_thw is not None and (torch.is_tensor(video_grid_thw) and video_grid_thw.numel() > 0)
        if "mm_token_type_ids" in inspect.signature(self.rope_index_func).parameters:
            mm_token_type_ids = torch.zeros_like(input_ids)
            if has_image_grid:
                mm_token_type_ids[input_ids == self.processor.image_token_id] = 1
            if has_video_grid:
                mm_token_type_ids[input_ids == self.processor.video_token_id] = 2
            kwargs["mm_token_type_ids"] = mm_token_type_ids
        position_ids, _ = self.rope_index_func(
            input_ids,
            image_grid_thw=image_grid_thw if has_image_grid else None,
            video_grid_thw=video_grid_thw if has_video_grid else None,
            attention_mask=attention_mask,
            **kwargs,
        )
        return self._concat_text_position_ids(position_ids)

    def _engine_input_ids(self, input_ids):
        """Collapse each vision block to one image or video placeholder for serving."""
        media_token_ids = {self.config.image_token_id, self.config.video_token_id}
        vision_start_id = self.config.vision_start_token_id
        vision_end_id = self.config.vision_end_token_id

        result = []
        i = 0
        while i < len(input_ids):
            if input_ids[i] == vision_start_id:
                result.append(vision_start_id)
                i += 1
                # Keep one placeholder from the expanded image or video block.
                found_pad = False
                while i < len(input_ids) and input_ids[i] in media_token_ids:
                    if not found_pad:
                        result.append(int(input_ids[i]))
                        found_pad = True
                    i += 1
                # Append vision_end if present
                if i < len(input_ids) and input_ids[i] == vision_end_id:
                    result.append(vision_end_id)
                    i += 1
            else:
                result.append(input_ids[i])
                i += 1
        return result

    @staticmethod
    def _concat_text_position_ids(position_ids):
        seq_len = position_ids.shape[-1]
        text_position_ids = torch.arange(seq_len, device=position_ids.device).expand(1, *position_ids.shape[1:])
        return torch.concat([text_position_ids, position_ids], dim=0)

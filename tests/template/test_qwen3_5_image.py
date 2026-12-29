# Copyright (c) ModelScope Contributors. All rights reserved.


def test_image_pixel_defaults_follow_processor():
    from types import SimpleNamespace

    from twinkle.template.qwen3_5_vl import Qwen3_5Template

    template = Qwen3_5Template.__new__(Qwen3_5Template)
    template.processor = SimpleNamespace(image_processor=SimpleNamespace(
        size={'shortest_edge': 4096, 'longest_edge': 65536}, patch_size=16, merge_size=2))
    template._image_kwargs = {'min_pixels': 8192}
    template._init_vision_config()
    assert template._image_fetch_kwargs == {'min_pixels': 8192, 'max_pixels': 65536}
    assert template._image_kwargs == {'min_pixels': 8192}

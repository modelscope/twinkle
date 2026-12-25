# Copyright (c) ModelScope Contributors. All rights reserved.
# Template mapping: model name pattern -> template name. Qwen3.6 / Qwen3.8 share Qwen3.5's
# architecture and template; their chat_template semantic differences are handled by the jinja itself.
MODEL_TEMPLATE_MAPPING = {
    'Qwen3.5': 'Qwen3_5Template',
    'Qwen3.6': 'Qwen3_5Template',
    'Qwen3.8': 'Qwen3_5Template',
    'Qwen4': 'Qwen3_5Template',
    'qwen4': 'Qwen3_5Template',
    # DeepSeek-V4 uses its own chat markup, so it maps to DeepseekV4Template rather than the default.
    # Substring match is case-sensitive, so cover the org-prefixed and bare spellings callers use.
    'DeepSeek-V4': 'DeepseekV4Template',
    'deepseek-v4': 'DeepseekV4Template',
    'Deepseek-V4': 'DeepseekV4Template',
    # Add more model-template mappings here as needed
    # 'ModelName': 'TemplateName',
}

# Default template for models not in the mapping
DEFAULT_TEMPLATE = 'Template'


def get_template_for_model(model_name: str) -> str:
    """Get the template name for a model: first substring match in the mapping, else the default.

    Args:
        model_name: The name or identifier of the model (e.g., 'Qwen3.5-4B')

    Returns:
        The template name to use (e.g., 'Qwen3_5Template' or 'Template')
    """
    for pattern, template in MODEL_TEMPLATE_MAPPING.items():
        if pattern in model_name:
            return template
    return DEFAULT_TEMPLATE

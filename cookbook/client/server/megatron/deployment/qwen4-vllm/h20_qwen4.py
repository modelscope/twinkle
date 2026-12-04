"""Read the released Qwen4 checkpoint using the Qwen4Exp BF16 engine in vLLM 0.33."""


def register():
    from transformers import Qwen4ExpConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING, AutoConfig

    if 'qwen4_moe' in CONFIG_MAPPING:
        return

    class Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = 'qwen4_moe'

        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            # vLLM PR 71659 maps these model types to the same implementation.
            # Keep all dimensions, weights and tokenizer assets from the actual checkpoint.
            if config_dict.get('architectures') != ['Qwen4MoeForConditionalGeneration']:
                raise ValueError('Expected the released Qwen4 MoE conditional-generation architecture')
            converted = dict(config_dict, model_type='qwen4_exp',
                             architectures=['Qwen4ExpForConditionalGeneration'])
            for section in ('text', 'vision'):
                key = f'{section}_config'
                converted[key] = dict(config_dict[key], model_type=f'qwen4_exp_{section}')
            return Qwen4ExpConfig.from_dict(converted, **kwargs)

    AutoConfig.register('qwen4_moe', Qwen4MoeConfig)

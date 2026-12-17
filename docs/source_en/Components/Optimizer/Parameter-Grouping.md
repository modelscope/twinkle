# Parameter Grouping

By default, `set_optimizer` splits trainable parameters into a weight decay group and a no-decay group based on "bias / one-dimensional or not"; both groups share the same learning rate. When you need different learning rates or weight decay per module (a smaller learning rate for the vision tower of a multimodal model, a larger one for `lora_B` with LoRA+), pass `param_groups_spec`:

```python
model.set_optimizer(
    'AdamW',
    lr=1e-4,
    param_groups_spec=[
        {'match': {'tower': 'vision_tower'}, 'lr': 1e-5},
        {'match': {'name': '*lora_B*'}, 'lr_mult': 16},
    ],
)
```

The rules form an ordered list, and the first matching rule takes effect:

```python
{
  'match': {                    # AND across the keys present
      'tower': 'vision_tower',  # module role, resolved by the backend to a parameter name prefix
      'name': '*lora_B*',       # fnmatch wildcard against the logical parameter name; a list is also allowed, OR within the list
      'ndim': 1,                # parameter dimension
      'module_type': 'Embedding',
  },
  'lr': 1e-5,                   # absolute learning rate, mutually exclusive with lr_mult
  'lr_mult': 2.0,               # multiplier on the group's base learning rate
  'weight_decay': 0.0,          # optional; when omitted, the group keeps its original decay category
}
```

- `tower`: one of `vision_tower`, `aligner`, `language_model`. The Transformers backend resolves the parameter name prefix of each role from the model's `ModelArch`; the Megatron backend resolves them from `visual._vision_tower` and `_aligner`. The aligner prefix is nested under the vision tower prefix, so an `aligner` rule only matches if it is placed before the `vision_tower` rule.
- `name`: wildcard match on the logical parameter name; LoRA parameter names look like `...lora_A.default.weight`.
- `ndim` / `module_type`: filter by parameter dimension and by the type of the module the parameter belongs to. On the Transformers backend, `module_type` runs an isinstance check on the parameter's module against `torch.nn.<module_type>` (for LoRA parameters, the wrapped module is used) and raises an error if the value is not a torch.nn class. The Megatron backend only supports `'Embedding'`, determined with mcore's `is_embedding_or_output_parameter` flag; other values raise an error.

Rules are validated first on both backends: `match` must be a non-empty dict whose keys are limited to the four above, `lr` and `lr_mult` are mutually exclusive, and a rule must change either lr or weight_decay; otherwise an error is raised.

Matching runs on the worker side against the real parameters, and the driver only passes the rule data, so this configuration takes effect across the Ray boundary. The Transformers backend splits the decay / no-decay groups into subgroups according to the rules, and each subgroup keeps `param_names` (the checkpoint depends on it). The Megatron backend translates each rule into an mcore `{ParamKey: ParamGroupOverride}` entry layered on top of the standard bias / wd-skip defaults; mcore merges all matching entries for each parameter, so each rule takes effect only the first time it matches that parameter, which reproduces first-match-wins.

`param_groups_spec` is applied before `galore_config` and `muon_config` reshape the parameter groups, so per-tower learning rate or LoRA+ rules own their parameters first.

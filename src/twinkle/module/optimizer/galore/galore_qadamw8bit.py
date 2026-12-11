# Copyright (c) ModelScope Contributors. All rights reserved.
# QGaLore (quantized GaLore) -- see https://arxiv.org/abs/2407.00088
"""QGaLore's quantized low-rank projection, provisioned from the external ``q_galore_torch`` package.

Subclasses the external optimizer so ``set_optimizer`` can resolve it by the twinkle-owned name
``QGaLoreAdamW8bit``. The base is imported lazily and falls back to ``object`` when the package is
absent, so importing twinkle never requires it; construction fails loudly with the install hint.
"""

try:
    from q_galore_torch import QGaLoreAdamW8bit as _QGaLoreAdamW8bit
except ImportError:
    _QGaLoreAdamW8bit = object


class QGaLoreAdamW8bit(_QGaLoreAdamW8bit):  # type: ignore[misc,valid-type]
    """8-bit AdamW with QGaLore's quantized low-rank gradient projection.

    A thin twinkle-named handle over ``q_galore_torch.QGaLoreAdamW8bit``; it reads the GaLore keys
    plus the quantization keys off each param group, installed by ``create_galore_param_groups``
    from a ``GaLoreConfig`` with ``quantize=True``.
    """

    def __init__(self, *args, **kwargs):
        if _QGaLoreAdamW8bit is object:
            raise ImportError('QGaLoreAdamW8bit (galore_quantization) requires the q_galore_torch package, please '
                              'install it by `pip install q_galore_torch`. If you hit an `absmax2` error, downgrade '
                              'bitsandbytes to 0.40.0. Alternatively drop galore_quantization to use plain GaLore.')
        super().__init__(*args, **kwargs)

# Copyright (c) ModelScope Contributors. All rights reserved.


def count_loss_tokens(model_input, ignore_index: int, *, loss_mask_fn=None) -> int:
    """Count scored tokens in one sequence or packing unit, optionally using the loss's own mask."""
    # A packing unit stays intact until the processor expands it into sequences.
    if isinstance(model_input, (list, tuple)):
        return sum(count_loss_tokens(item, ignore_index, loss_mask_fn=loss_mask_fn) for item in model_input)
    labels = model_input['labels']
    if loss_mask_fn is not None:
        import torch

        labels = torch.as_tensor(labels)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        return int(loss_mask_fn(model_input, labels).sum().item())
    if hasattr(labels, 'ne'):
        return int(labels.ne(ignore_index).sum().item())
    return sum(int(token != ignore_index) for token in labels)


def require_whole_pairs(rows: int, what: str = 'chosen/rejected pairs') -> None:
    """Fail loudly when a rank received an odd row count: one interleaved pair was split across ranks."""
    assert rows % 2 == 0, (
        f'This data-parallel rank received only {rows} rows, which cannot form whole {what}. '
        'The batch has too few records for the number of data-parallel ranks; send at least one pair per rank.')


def reference_kl_per_token(ref_logps, logps):
    """Per-token reference KL, the k3 estimator ``exp(d) - d - 1`` with ``d = ref_logps - logps``.

    ``expm1`` keeps a small log-prob difference from rounding to zero in fp32; the clamps bound the
    exponential and keep a negative round-off from reaching the loss.
    """
    import torch

    d = torch.clamp(ref_logps - logps, min=-20.0, max=20.0)
    return torch.clamp(torch.expm1(d) - d, min=-10.0, max=10.0)

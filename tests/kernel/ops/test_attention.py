def test_attention_causality():
    import torch

    from twinkle.kernel.ops.sdpa_attention.npu import npu_sdpa_attention_forward

    module = torch.nn.Module()
    module.is_causal = False
    # Equal logits give the mean of the visible values.
    key = torch.zeros(1, 1, 2, 1)
    value = torch.tensor([1., 3.]).view_as(key)

    def attend(query, causal=None, mask=None):
        return npu_sdpa_attention_forward(module, query, key, value, mask, is_causal=causal)[0].flatten()

    assert attend(key).tolist() == [2., 2.]
    assert attend(key, True).tolist() == [1., 2.]
    module.is_causal = True
    assert attend(key, False).tolist() == [2., 2.]
    mask = torch.tensor([False, True]).view(1, 1, 1, 2)
    assert attend(key, True, mask).tolist() == [3., 3.]

    query = key[:, :, :1]
    decode = torch.jit.trace(lambda q: attend(q, True), query)
    assert decode(query).item() == 2.


def test_attention_signature():
    import inspect

    from twinkle.kernel.ops.sdpa_attention.npu import npu_sdpa_attention_forward

    sig = inspect.signature(npu_sdpa_attention_forward)
    params = list(sig.parameters)
    assert params[:5] == ['module', 'query', 'key', 'value', 'attention_mask']
    assert sig.parameters['dropout'].default == 0.0
    assert sig.parameters['scaling'].default is None
    assert sig.parameters['is_causal'].default is None
# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from torch import nn

from twinkle.model.host_embedding import HostEmbedding


def test_cpu_outputs_do_not_alias_staging():
    embedding = nn.Embedding(8, 2).requires_grad_(False)
    with torch.no_grad():
        embedding.weight.copy_(torch.arange(16).reshape(8, 2))
    host = HostEmbedding(embedding)

    first = host(torch.tensor([[1, 2, 3], [4, 5, 6]]))
    expected = first.clone()
    host(torch.tensor([7, 0]))

    torch.testing.assert_close(first, expected)


def test_staging_can_be_reused_after_inference():
    host = HostEmbedding(nn.Embedding(8, 3).requires_grad_(False))
    with torch.inference_mode():
        host._staging_buffer(4, use_event=False)

    buffer, _ = host._staging_buffer(2, use_event=False)
    ids = torch.tensor([1, 3])
    torch.index_select(host.weight, 0, ids, out=buffer)
    torch.testing.assert_close(buffer, host.weight[ids])


def test_legacy_full_checkpoint_strict_load():
    host = HostEmbedding(nn.Embedding(4, 2).requires_grad_(False))
    expected = torch.arange(8, dtype=torch.float32).reshape(4, 2)

    host.load_state_dict({'weight': expected}, strict=True)

    torch.testing.assert_close(host.weight, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='pinned staging requires CUDA')
def test_cuda_staging_matches_embedding_across_sequence_lengths():
    embedding = nn.Embedding(64, 8).requires_grad_(False)
    host = HostEmbedding(embedding)
    for n in (129, 17, 300):
        ids = torch.randint(0, 64, (2, n), device='cuda')
        torch.testing.assert_close(host(ids), embedding(ids.cpu()).cuda())

# Copyright (c) ModelScope Contributors. All rights reserved.

"""slice_dp collection must reassemble in DATA-RANK order (dr = dp_idx * fsdp_ws + fsdp_idx),
with the expected order computed from the mesh array, never via the product's own helpers."""
import numpy as np
import pytest
import torch

from twinkle import DeviceMesh
from twinkle.infra.collectors import dp_flatten, tensor_dict


def _worker_data_ranks(mesh, n_workers):
    """Independent oracle: actor i owns global ranks [i*stride, (i+1)*stride); read its
    (fsdp, dp) coordinates straight from the mesh array and compute the dispatch data rank."""
    stride = max(1, mesh.world_size // n_workers)
    array = np.asarray(mesh.mesh)
    names = list(mesh.mesh_dim_names)
    fsdp_ws = array.shape[names.index('fsdp')] if 'fsdp' in names else 1
    coord_of = {int(array[c]): c for c in np.ndindex(array.shape)}
    ranks = []
    for i in range(n_workers):
        coord = coord_of[i * stride]
        dp = coord[names.index('dp')] if 'dp' in names else 0
        fsdp = coord[names.index('fsdp')] if 'fsdp' in names else 0
        ranks.append(dp * fsdp_ws + fsdp)
    return ranks


def _tagged_lists(mesh, n_workers, rows_per_shard=None):
    drs = _worker_data_ranks(mesh, n_workers)
    outputs = []
    for dr in drs:
        n = 1 if rows_per_shard is None else rows_per_shard[dr]
        outputs.append([f'dr{dr}_row{j}' for j in range(n)])
    return outputs, drs


def test_fsdp2dp2_row_identity():
    mesh = DeviceMesh.from_sizes(fsdp_size=2, dp_size=2)
    outputs, drs = _tagged_lists(mesh, 4)
    assert drs == [0, 2, 1, 3]  # the transpose that permuted worker-order collection
    merged = dp_flatten(outputs, mesh)
    assert merged == [f'dr{dr}_row0' for dr in range(4)]


def test_fsdp2dp2_tensor_dict_list_channel():
    mesh = DeviceMesh.from_sizes(fsdp_size=2, dp_size=2)
    drs = _worker_data_ranks(mesh, 4)
    outputs = [{'logps': [torch.full((1, 2), float(dr))]} for dr in drs]
    merged = tensor_dict(outputs, mesh)
    rows = merged['logps'][:, 0].tolist()
    assert rows == [0.0, 1.0, 2.0, 3.0]


def test_stride_gt1_keeps_all_nominated_actors():
    mesh = DeviceMesh.from_sizes(fsdp_size=2, dp_size=2, tp_size=2)
    assert mesh.world_size == 8
    outputs, drs = _tagged_lists(mesh, 4)  # 4 actors, stride 2
    assert drs == [0, 2, 1, 3]
    merged = dp_flatten(outputs, mesh)
    assert merged == [f'dr{dr}_row0' for dr in range(4)]


@pytest.mark.parametrize('kwargs,n_workers', [
    ({'dp_size': 4}, 4),
    ({'fsdp_size': 4}, 4),
])
def test_identity_meshes_unchanged(kwargs, n_workers):
    mesh = DeviceMesh.from_sizes(**kwargs)
    outputs, drs = _tagged_lists(mesh, n_workers)
    assert drs == list(range(n_workers))
    assert dp_flatten(outputs, mesh) == [item for sublist in outputs for item in sublist]


def test_unequal_shard_row_counts():
    mesh = DeviceMesh.from_sizes(fsdp_size=2, dp_size=2)
    rows_per_shard = {0: 1, 1: 3, 2: 2, 3: 4}
    outputs, _ = _tagged_lists(mesh, 4, rows_per_shard)
    merged = dp_flatten(outputs, mesh)
    expected = [f'dr{dr}_row{j}' for dr in range(4) for j in range(rows_per_shard[dr])]
    assert merged == expected


def test_single_output_passthrough():
    mesh = DeviceMesh.from_sizes(fsdp_size=2, dp_size=2)
    assert dp_flatten([['a', 'b']], mesh) == ['a', 'b']
    single = {'logps': [torch.zeros(1, 2)]}
    assert tensor_dict([single], mesh)['logps'].shape == (1, 2)


def test_empty_outputs():
    mesh = DeviceMesh.from_sizes(fsdp_size=2, dp_size=2)
    assert dp_flatten([], mesh) == []
    assert tensor_dict([], mesh) == {}


def test_tensor_dict_preserves_response_framed_rows():
    mesh = DeviceMesh.from_sizes(dp_size=2)
    rows = [torch.full((length, 3), float(index)) for index, length in enumerate((2, 1, 3))]
    outputs = [
        {'logits': rows[:1], 'field_frames': {'logits': 'response'}},
        {'logits': rows[1:], 'field_frames': {'logits': 'response'}},
    ]
    merged = tensor_dict(outputs, mesh)
    assert isinstance(merged['logits'], list)
    assert len(merged['logits']) == 3
    for actual, expected in zip(merged['logits'], rows):
        torch.testing.assert_close(actual, expected)

    single = tensor_dict([outputs[0]], mesh)
    assert isinstance(single['logits'], list)
    assert len(single['logits']) == 1
    torch.testing.assert_close(single['logits'][0], rows[0])


def test_tensor_dict_mixed_tensor_and_variable_seq_list():
    """A variable-seq channel is a STACKED tensor on ranks whose local micro-batches share a shape
    and a per-micro-batch LIST on ranks that do not; tensor_dict must flatten both domains in
    data-rank order."""
    mesh = DeviceMesh.from_sizes(dp_size=2)
    drs = _worker_data_ranks(mesh, 2)
    assert drs == [0, 1]
    # dr0: two equal-shape micro-batches -> one stacked [2, 3, ...] tensor (rows tagged 0, 1)
    stacked = torch.stack([torch.full((3,), 0.0), torch.full((3,), 1.0)])
    # dr1: two unequal micro-batches -> per-mb list ([2, ...] and [4, ...]; rows tagged 2, 3)
    per_mb = [torch.full((2,), 2.0), torch.full((4,), 3.0)]
    outputs = [{'routed_experts': stacked}, {'routed_experts': per_mb}]
    merged = tensor_dict(outputs, mesh)['routed_experts']
    # 4 rows in data-rank then micro-batch order; seq dim padded to the max (4), tags intact
    assert merged.shape == (4, 4)
    assert merged[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0]
    # the short rows' pad tail carries the representable pad sentinel, never a fabricated row
    assert merged[0, 3].item() == -200.0 and merged[2, 2].item() == -200.0
    # reverse symmetry: list-first ordering takes the same flatten path
    merged_rev = tensor_dict([{'routed_experts': per_mb}, {'routed_experts': stacked}], mesh)
    assert merged_rev['routed_experts'][:, 0].tolist() == [2.0, 3.0, 0.0, 1.0]

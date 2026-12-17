# Copyright (c) ModelScope Contributors. All rights reserved.
import numpy as np
import os
import pytest
from types import SimpleNamespace
from unittest.mock import patch

import twinkle
from twinkle import DeviceMesh, Platform
from twinkle.utils.device_mesh import data_parallel_width

twinkle.initialize(mode='local')


class TestDeviceMeshEquality:

    def test_equality_compares_rank_placement_and_parallel_axes(self):
        mesh = DeviceMesh.from_sizes(world_size=2, dp_size=2)
        assert mesh == DeviceMesh.from_sizes(world_size=2, dp_size=2)
        assert mesh != DeviceMesh.from_sizes(world_size=2, dp_size=2, sequence_parallel=True)
        assert mesh != DeviceMesh.from_sizes(world_size=2, tp_size=2)
        assert mesh != DeviceMesh(mesh=mesh.mesh[::-1].copy(), mesh_dim_names=mesh.mesh_dim_names)
        assert mesh != None  # noqa: E711


class TestDeviceMeshRanks:

    def test_dp_rank_only(self):
        mesh = DeviceMesh.from_sizes(dp_size=4)

        for rank in range(4):
            with patch.object(Platform, 'get_rank', return_value=rank):
                assert mesh.dp_rank == rank
                assert mesh.tp_rank is None
                assert mesh.pp_rank is None
                assert mesh.fsdp_rank is None

    def test_tp_rank_only(self):
        mesh = DeviceMesh.from_sizes(tp_size=4)
        # from_sizes default dp_size=1, dimension order (dp, tp)
        mesh_array = mesh.mesh.reshape(1, 4)

        for tp_idx in range(4):
            global_rank = int(mesh_array[0, tp_idx])
            with patch.object(Platform, 'get_rank', return_value=global_rank):
                assert mesh.tp_rank == tp_idx
                assert mesh.dp_rank == 0  # dp default is 1, so dp_rank is always 0
                assert mesh.pp_rank is None
                assert mesh.fsdp_rank is None

    def test_pp_rank_only(self):
        mesh = DeviceMesh.from_sizes(pp_size=4)
        # from_sizes dimension order (pp, dp), default dp_size=1
        mesh_array = mesh.mesh.reshape(4, 1)

        for pp_idx in range(4):
            global_rank = int(mesh_array[pp_idx, 0])
            with patch.object(Platform, 'get_rank', return_value=global_rank):
                assert mesh.pp_rank == pp_idx
                assert mesh.dp_rank == 0  # dp default is 1, so dp_rank is always 0
                assert mesh.tp_rank is None
                assert mesh.fsdp_rank is None

    def test_fsdp_rank_only(self):
        mesh = DeviceMesh.from_sizes(fsdp_size=4)
        # from_sizes dimension order (fsdp, dp), default dp_size=1
        mesh_array = mesh.mesh.reshape(4, 1)

        for fsdp_idx in range(4):
            global_rank = int(mesh_array[fsdp_idx, 0])
            with patch.object(Platform, 'get_rank', return_value=global_rank):
                assert mesh.fsdp_rank == fsdp_idx
                assert mesh.dp_rank == 0  # dp default is 1, so dp_rank is always 0
                assert mesh.tp_rank is None
                assert mesh.pp_rank is None

    def test_dp_tp_combination(self):
        mesh = DeviceMesh.from_sizes(dp_size=2, tp_size=4)

        mesh_array = mesh.mesh.reshape(2, 4)

        for dp_idx in range(2):
            for tp_idx in range(4):
                global_rank = int(mesh_array[dp_idx, tp_idx])
                with patch.object(Platform, 'get_rank', return_value=global_rank):
                    assert mesh.dp_rank == dp_idx
                    assert mesh.tp_rank == tp_idx
                    assert mesh.pp_rank is None
                    assert mesh.fsdp_rank is None

    def test_dp_fsdp_combination(self):
        mesh = DeviceMesh.from_sizes(dp_size=2, fsdp_size=4)
        # from_sizes dimension order (fsdp, dp)
        mesh_array = mesh.mesh.reshape(4, 2)

        for fsdp_idx in range(4):
            for dp_idx in range(2):
                global_rank = int(mesh_array[fsdp_idx, dp_idx])
                with patch.object(Platform, 'get_rank', return_value=global_rank):
                    assert mesh.fsdp_rank == fsdp_idx
                    assert mesh.dp_rank == dp_idx
                    assert mesh.tp_rank is None
                    assert mesh.pp_rank is None

    def test_tp_pp_combination(self):
        mesh = DeviceMesh.from_sizes(tp_size=2, pp_size=4)
        # from_sizes dimension order (pp, dp, tp), default dp_size=1
        mesh_array = mesh.mesh.reshape(4, 1, 2)

        for pp_idx in range(4):
            for tp_idx in range(2):
                global_rank = int(mesh_array[pp_idx, 0, tp_idx])
                with patch.object(Platform, 'get_rank', return_value=global_rank):
                    assert mesh.pp_rank == pp_idx
                    assert mesh.tp_rank == tp_idx
                    assert mesh.dp_rank == 0  # dp default is 1, so dp_rank is always 0
                    assert mesh.fsdp_rank is None

    def test_dp_tp_pp_combination(self):
        mesh = DeviceMesh.from_sizes(dp_size=2, tp_size=2, pp_size=2)
        # from_sizes dimension order (pp, dp, tp)
        mesh_array = mesh.mesh.reshape(2, 2, 2)

        for pp_idx in range(2):
            for dp_idx in range(2):
                for tp_idx in range(2):
                    global_rank = int(mesh_array[pp_idx, dp_idx, tp_idx])
                    with patch.object(Platform, 'get_rank', return_value=global_rank):
                        assert mesh.pp_rank == pp_idx
                        assert mesh.dp_rank == dp_idx
                        assert mesh.tp_rank == tp_idx
                        assert mesh.fsdp_rank is None

    def test_dp_fsdp_tp_combination(self):
        mesh = DeviceMesh.from_sizes(dp_size=2, fsdp_size=2, tp_size=2)
        # from_sizes dimension order (fsdp, dp, tp)
        mesh_array = mesh.mesh.reshape(2, 2, 2)

        for fsdp_idx in range(2):
            for dp_idx in range(2):
                for tp_idx in range(2):
                    global_rank = int(mesh_array[fsdp_idx, dp_idx, tp_idx])
                    with patch.object(Platform, 'get_rank', return_value=global_rank):
                        assert mesh.fsdp_rank == fsdp_idx
                        assert mesh.dp_rank == dp_idx
                        assert mesh.tp_rank == tp_idx
                        assert mesh.pp_rank is None

    def test_all_dimensions_combination(self):
        mesh = DeviceMesh.from_sizes(dp_size=2, fsdp_size=2, tp_size=2, pp_size=2)
        # from_sizes dimension order (fsdp, pp, dp, tp)
        mesh_array = mesh.mesh.reshape(2, 2, 2, 2)

        for fsdp_idx in range(2):
            for pp_idx in range(2):
                for dp_idx in range(2):
                    for tp_idx in range(2):
                        global_rank = int(mesh_array[fsdp_idx, pp_idx, dp_idx, tp_idx])
                        with patch.object(Platform, 'get_rank', return_value=global_rank):
                            assert mesh.fsdp_rank == fsdp_idx
                            assert mesh.pp_rank == pp_idx
                            assert mesh.dp_rank == dp_idx
                            assert mesh.tp_rank == tp_idx

    def test_custom_mesh(self):
        mesh_array = np.arange(16).reshape(2, 2, 4)
        mesh = DeviceMesh(mesh=mesh_array, mesh_dim_names=('pp', 'dp', 'tp'))

        for pp_idx in range(2):
            for dp_idx in range(2):
                for tp_idx in range(4):
                    global_rank = int(mesh_array[pp_idx, dp_idx, tp_idx])
                    with patch.object(Platform, 'get_rank', return_value=global_rank):
                        assert mesh.pp_rank == pp_idx
                        assert mesh.dp_rank == dp_idx
                        assert mesh.tp_rank == tp_idx
                        assert mesh.fsdp_rank is None

    def test_rank_not_in_mesh(self):
        mesh = DeviceMesh.from_sizes(dp_size=4)

        with patch.object(Platform, 'get_rank', return_value=100):
            assert mesh.dp_rank is None
            assert mesh.tp_rank is None
            assert mesh.pp_rank is None
            assert mesh.fsdp_rank is None

    def test_world_sizes(self):
        mesh = DeviceMesh.from_sizes(dp_size=2, fsdp_size=3, tp_size=4, pp_size=5)

        assert mesh.dp_world_size == 2
        assert mesh.fsdp_world_size == 3
        assert mesh.tp_world_size == 4
        assert mesh.pp_world_size == 5
        assert mesh.world_size == 2 * 3 * 4 * 5

    def test_data_rank_with_dp_only(self):
        mesh = DeviceMesh.from_sizes(dp_size=4)

        for rank in range(4):
            with patch.object(Platform, 'get_rank', return_value=rank):
                assert mesh.data_rank == rank

    def test_data_rank_with_fsdp_only(self):
        mesh = DeviceMesh.from_sizes(fsdp_size=4)

        for rank in range(4):
            with patch.object(Platform, 'get_rank', return_value=rank):
                assert mesh.data_rank == rank

    def test_data_rank_with_dp_fsdp(self):
        mesh = DeviceMesh.from_sizes(dp_size=2, fsdp_size=3)
        # from_sizes dimension order (fsdp, dp)
        mesh_array = mesh.mesh.reshape(3, 2)

        for fsdp_idx in range(3):
            for dp_idx in range(2):
                global_rank = int(mesh_array[fsdp_idx, dp_idx])
                with patch.object(Platform, 'get_rank', return_value=global_rank):
                    # data_rank formula: dp_rank * fsdp_world_size + fsdp_rank
                    expected_data_rank = dp_idx * 3 + fsdp_idx
                    assert mesh.data_rank == expected_data_rank


class TestFromSizesTileGuard:
    """defect81 gate: declared axes must tile world_size, checked BEFORE the reshape.

    PLAN (case | input | expected | failure it kills):
    1 under-declared no residual | fsdp2, world4 | ValueError 'does not tile' | bare numpy
      'cannot reshape' preempting the caller's size guard (NRA178 exact old red)
    2 exact tiling | fsdp2 dp2, world4 | mesh (2,2) | over-rejection of the correct spec
    3 residual divisible | fsdp2 dp-1, world4 | dp inferred 2, mesh (2,2) | residual-axis
      false rejection
    4 residual not divisible | fsdp3 dp-1, world4 | ValueError 'does not tile' | numpy
      reshape crash on a non-divisible residual
    5 over-declared | fsdp2 dp4, world4 | ValueError 'does not tile' | silently truncating
      ranks to a smaller mesh
    6 auto-expansion | fsdp2, world default | world becomes 2, GREEN | breaking the
      world_size-only caller path
    Reverse-verify: deleting the pre-reshape guard turns 1/4/5 into bare numpy ValueError
    (message lacks 'does not tile'); 2/3/6 stay GREEN.
    """

    def test_under_declared_no_residual_fails_actionably(self):
        with pytest.raises(ValueError, match='does not tile world_size=4'):
            DeviceMesh.from_sizes(world_size=4, fsdp_size=2)

    def test_exact_tiling_passes(self):
        mesh = DeviceMesh.from_sizes(world_size=4, fsdp_size=2, dp_size=2)
        assert mesh.mesh.shape == (2, 2)

    def test_residual_divisible_infers_axis(self):
        mesh = DeviceMesh.from_sizes(world_size=4, fsdp_size=2, dp_size=-1)
        assert mesh.mesh.shape == (2, 2)
        assert mesh.dp_world_size == 2

    def test_residual_not_divisible_fails_actionably(self):
        with pytest.raises(ValueError, match='does not tile world_size=4'):
            DeviceMesh.from_sizes(world_size=4, fsdp_size=3, dp_size=-1)

    def test_over_declared_fails_actionably(self):
        with pytest.raises(ValueError, match='does not tile world_size=4'):
            DeviceMesh.from_sizes(world_size=4, fsdp_size=2, dp_size=4)

    def test_auto_expansion_unchanged(self):
        mesh = DeviceMesh.from_sizes(fsdp_size=2)
        assert mesh.world_size == 2


class TestDataParallelWidth:
    """``data_parallel_width``: the least batch a ``slice_dp`` dispatch may receive.

    PLAN (case | input | expected | failure it kills):
    dp2 x fsdp2 | a real mesh | 4 = dp * fsdp (the data ranks) | padding to the dp axis only
    dp1        | a mesh without fsdp | 1 | reading a missing attribute as the width
    bare dp   | an object exposing only ``dp_world_size`` | 1 | reading the dp axis alone, which
    ignores the fsdp / ulysses axes the data is split over as well
    none       | no mesh at all | 1 | a TypeError on the un-meshed (single-process) build
    Reverse-verify: reading ``dp_world_size`` instead turns case 1 into 2.
    """

    @pytest.mark.parametrize(
        'mesh, expected',
        [
            (DeviceMesh.from_sizes(world_size=4, dp_size=2, fsdp_size=2), 4),
            (DeviceMesh.from_sizes(world_size=2, tp_size=2), 1),
            (SimpleNamespace(dp_world_size=3), 1),
            (None, 1),
        ],
    )
    def test_width(self, mesh, expected):
        assert data_parallel_width(mesh) == expected

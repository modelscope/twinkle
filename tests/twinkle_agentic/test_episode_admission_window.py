"""Admission credit follows acknowledged member episodes, not collected physical rows."""

import copy
from concurrent.futures import Future

from twinkle_agentic.async_rl.streaming_driver import StreamingDriver, _Episode, _Group
from twinkle_agentic.rollout.multi_turn import RolloutStatus


class _Rollout:
    def __init__(self):
        self.futures_by_episode = {}
        self.trajectories_by_episode = {}

    def step(self, trajectory, *, episode_id=None, **_kwargs):
        future = Future()
        self.futures_by_episode[episode_id] = future
        self.trajectories_by_episode[episode_id] = copy.deepcopy(trajectory)
        return future

    def stop(self, *_args, **_kwargs):
        return None


def _finish_groups(driver, rollout, groups, rows_per_episode):
    with driver._lock:
        for group in groups:
            for episode in group.members:
                trajectory = rollout.trajectories_by_episode[episode.episode_id]
                rollout.futures_by_episode[episode.episode_id].set_result(
                    (
                        [copy.deepcopy(trajectory) for _ in range(rows_per_episode)],
                        RolloutStatus(episode_id=episode.episode_id, done=True, turns=1, token_lengths=(4, 6)),
                    )
                )
                driver._handle(*driver._events.get_nowait())


def _group(key, *, members=4, role=""):
    group = _Group(key=str(key), row={"prompt": key})
    group.members = [
        _Episode(episode_id=f"{key}:{index}", group=group, role=role, version=0) for index in range(members)
    ]
    return group


def test_collected_rows_do_not_credit_episode_reservations():
    rollout = _Rollout()
    driver = StreamingDriver([{"prompt": 0}], rollout, batch_size=8, num_generations=4, max_steps=1, max_staleness=1)
    try:
        with driver._lock:
            driver._admit()
            group = next(iter(driver._groups.values()))
            _finish_groups(driver, rollout, [group], rows_per_episode=3)

        rows, _ = driver._next_batch()
        assert len(rows) == 12
        assert driver._open_member_reservations() == 4
        assert driver._capacity() == 16

        # A pull acknowledges the previous delivery even when max_steps means no next batch.
        assert driver._next_batch() is None
        assert driver._consumed_batches == 1
        assert driver._open_member_reservations() == 0
        assert driver._capacity() == 24
        assert driver._admission_allowance() == 16
    finally:
        driver.close()


def test_single_row_delivery_uses_one_episode_per_row():
    rollout = _Rollout()
    driver = StreamingDriver(
        [{"prompt": 0}, {"prompt": 1}], rollout, batch_size=8, num_generations=4, max_steps=1, max_staleness=1
    )
    try:
        with driver._lock:
            driver._admit()
            groups = list(driver._groups.values())
            _finish_groups(driver, rollout, groups, rows_per_episode=1)

        rows, _ = driver._next_batch()
        assert len(rows) == 8
        assert driver._open_member_reservations() == 8
        assert driver._capacity() == 16
        assert driver._next_batch() is None
        assert driver._open_member_reservations() == 0
        assert driver._capacity() == 24
        assert driver._admission_allowance() == 16
    finally:
        driver.close()


def test_missing_member_keeps_its_regeneration_quota():
    driver = StreamingDriver([], _Rollout(), batch_size=8, num_generations=4, max_staleness=1)
    try:
        group = _group("0")
        with driver._lock:
            group.members[0].lost = True
            group.missing = 1
            driver._groups[group.key] = group
        assert driver._open_member_reservations() == 4
        assert driver._capacity() == 16
    finally:
        driver.close()


def test_missing_member_checkpoint_does_not_count_lost_member_as_live():
    group = _group("0")
    group.members[0].lost = True
    group.missing = 1
    source = StreamingDriver([], _Rollout(), batch_size=8, num_generations=4)
    try:
        with source._lock:
            source._groups[group.key] = group
            source._live = 3
        state = source.state_dict()
        assert state["live"] == 3
        assert state["active_live"] == 3
        assert state["unacked_live"] == 0
    finally:
        source.close()

    rollout = _Rollout()
    restored = StreamingDriver([], rollout, batch_size=8, num_generations=4)
    try:
        restored.load_state_dict(state)
        assert restored._live == 4
        assert restored._open_member_reservations() == 4
        assert len(rollout.futures_by_episode) == 4
    finally:
        restored._pending.clear()
        restored.close()


def test_policy_version_cannot_exceed_open_reservation_capacity():
    driver = StreamingDriver([], _Rollout(), batch_size=8, num_generations=4, max_staleness=1)
    try:
        with driver._lock:
            driver._base_version = 0
            driver._version = 5
            driver._consumed_batches = 3
            # The retained cumulative ceiling is (5 + 2) * 8 = 56, but the fixed lookahead
            # allowance remains 16 members.
            assert driver._capacity() == 56
            assert driver._admission_allowance() == 16
    finally:
        driver.close()


def test_repeated_admit_spends_the_lookahead_once():
    rollout = _Rollout()
    driver = StreamingDriver(
        [{"prompt": index} for index in range(20)], rollout, batch_size=8, num_generations=4, max_staleness=1
    )
    try:
        with driver._lock:
            driver._admit()
            assert driver._live == 16
            assert driver._open_member_reservations() == 16
            assert driver._admission_allowance() == 0
            assert len(driver._groups) == 4

            driver._admit()
            assert driver._live == 16
            assert len(driver._groups) == 4
            _finish_groups(driver, rollout, list(driver._groups.values()), rows_per_episode=1)
    finally:
        driver.close()


def test_unacked_ready_and_version_do_not_refill_the_window():
    rollout = _Rollout()
    driver = StreamingDriver(
        [{"prompt": index} for index in range(20)], rollout, batch_size=8, num_generations=4, max_staleness=1
    )
    try:
        with driver._lock:
            driver._admit()
            groups = list(driver._groups.values())
            _finish_groups(driver, rollout, groups[:2], rows_per_episode=1)
            assert driver._ready_rows == 8
            assert driver._open_member_reservations() == 16
            assert driver._admission_allowance() == 0

            driver._version = 5
            driver._admit()
            assert len(driver._groups) == 2
            assert driver._ready_rows == 8

            rows, _ = driver._next_batch()
            assert len(rows) == 8
            assert len(driver._unacked) == 2
            assert driver._open_member_reservations() == 16
            assert driver._admission_allowance() == 0

            driver._admit()
            assert len(driver._groups) == 2
            driver._acknowledge_delivery()
            assert driver._open_member_reservations() == 8
            assert driver._admission_allowance() == 8
            driver._admit()
            assert len(driver._groups) == 4
            assert driver._open_member_reservations() == 16
            assert driver._admission_allowance() == 0

            driver._version = 99
            driver._admit()
            assert len(driver._groups) == 4
            _finish_groups(driver, rollout, list(driver._groups.values()), rows_per_episode=1)
    finally:
        driver.close()


def test_batch_tail_checkpoint_uses_handed_not_batch_size_for_overshoot():
    group = _group("0")
    for episode in group.members:
        episode.deliver = [{"row": index} for index in range(3)]
    source = StreamingDriver([], _Rollout(), batch_size=8, num_generations=4)
    try:
        with source._lock:
            source._handed = 1
            source._live = 4
            source._unacked = [group]
        # The delivery has 12 physical rows. Eight rows are not the whole batch.
        state = source.state_dict(trained_rows=12)
        assert state["handed"] == 1
        assert state["replay_skip_rows"] == 12
    finally:
        source.close()

    rollout = _Rollout()
    restored = StreamingDriver([], rollout, batch_size=8, num_generations=4)
    try:
        restored.load_state_dict(state)
        assert restored._replay_skip_rows == 0
        assert restored._counters["resumed_queries"] == 0
        assert not rollout.futures_by_episode
        assert restored._open_member_reservations() == 0
    finally:
        restored.close()


def test_mid_batch_checkpoint_replays_overshoot_rows_after_batch_size():
    group = _group("0")
    for episode in group.members:
        episode.deliver = [{"row": index} for index in range(3)]
    source = StreamingDriver([], _Rollout(), batch_size=8, num_generations=4)
    try:
        with source._lock:
            source._handed = 1
            source._live = 4
            source._unacked = [group]
        # Eight trained rows exceed batch_size=8's equality threshold in the old check, but four
        # rows of the 12-row collected delivery are still untrained and must be replayed.
        state = source.state_dict(trained_rows=8)
        assert state["handed"] == 0
        assert state["replay_skip_rows"] == 8
    finally:
        source.close()

    rollout = _Rollout()
    restored = StreamingDriver([], rollout, batch_size=8, num_generations=4)
    try:
        restored.load_state_dict(state)
        assert restored._counters["resumed_queries"] == 1
        assert len(rollout.futures_by_episode) == 4
        assert restored._open_member_reservations() == 4
        _finish_groups(restored, rollout, list(restored._groups.values()), rows_per_episode=1)
    finally:
        restored._pending.clear()
        restored.close()


def test_second_checkpoint_adds_the_replayed_prefix_to_the_remaining_rows():
    source_rollout = _Rollout()
    source = StreamingDriver(
        [{"prompt": 0}, {"prompt": 1}],
        source_rollout,
        batch_size=8,
        num_generations=4,
        max_steps=3,
        max_staleness=1,
    )
    try:
        with source._lock:
            source._admit()
            groups = [source._groups["0"], source._groups["1"]]
        _finish_groups(source, source_rollout, groups[:1], rows_per_episode=1)
        _finish_groups(source, source_rollout, groups[1:], rows_per_episode=2)
        rows, _ = source._next_batch()
        assert len(rows) == 12

        first = source.state_dict(trained_rows=4)
        assert first["replay_skip_rows"] == 4
    finally:
        source.close()

    restored_rollout = _Rollout()
    restored = StreamingDriver([], restored_rollout, batch_size=8, num_generations=4, max_steps=3, max_staleness=1)
    try:
        restored.load_state_dict(first)
        restored_groups = [restored._groups["0"], restored._groups["1"]]
        _finish_groups(restored, restored_rollout, restored_groups[:1], rows_per_episode=1)
        _finish_groups(restored, restored_rollout, restored_groups[1:], rows_per_episode=2)
        remaining, facts = restored._next_batch()
        assert len(remaining) == facts["num_rows"] == 8

        # The trainer reports the rows of this (remaining) delivery, not the four rows that the
        # first checkpoint already covered. A partial second checkpoint must persist 4 + 2 = 6.
        partial = restored.state_dict(trained_rows=2)
        assert partial["replay_skip_rows"] == 6
        assert partial["handed"] == 0

        # After all remaining rows, 4 + 8 covers the original 12-row delivery.
        complete = restored.state_dict(trained_rows=facts["num_rows"])
        assert complete["replay_skip_rows"] == 12
        assert complete["handed"] == 1
    finally:
        restored.close()

    rollout = _Rollout()
    resumed = StreamingDriver([], rollout, batch_size=8, num_generations=4, max_steps=3, max_staleness=1)
    try:
        resumed.load_state_dict(complete)
        assert resumed._groups == {}
        assert not rollout.futures_by_episode
    finally:
        resumed.close()

# Copyright (c) ModelScope Contributors. All rights reserved.

import copy
from concurrent.futures import Future

import torch

from twinkle.utils.trainer_state import dump_trainer_state, load_trainer_state
from twinkle_agentic.async_rl import StreamingDriver
from twinkle_agentic.rollout.multi_turn import RolloutStatus


def _through_checkpoint(state, tmp_path):
    """What a resume hands back after the state went through ``trainer_state.json`` + its sidecar."""
    path = tmp_path / 'trainer_state.json'
    dump_trainer_state({'cur_step': 3, 'component_states': {'streaming_driver': state}}, path, indent=2)
    return load_trainer_state(str(path))['component_states']['streaming_driver']


class _Rollout:
    def __init__(self):
        self.calls = []
        self.futures = []
        self.futures_by_episode = {}
        self.trajectories_by_episode = {}

    def step(self, trajectory, *, episode_id=None, **_kwargs):
        self.calls.append(copy.deepcopy(trajectory))
        future = Future()
        self.futures.append(future)
        if episode_id is not None:
            self.futures_by_episode[episode_id] = future
            self.trajectories_by_episode[episode_id] = copy.deepcopy(trajectory)
        return future

    def stop(self, *_args, **_kwargs):
        return None


def _finish(driver, rollout):
    for future in rollout.futures:
        if not future.done():
            future.set_result(([], RolloutStatus(done=True)))
    driver.close()


def _finish_groups(driver, rollout, groups):
    for group in groups:
        for episode in group.members:
            future = rollout.futures_by_episode[episode.episode_id]
            future.set_result((
                [rollout.trajectories_by_episode[episode.episode_id]],
                RolloutStatus(done=True),
            ))
            driver._handle(*driver._events.get_nowait())


def test_component_state_restores_cumulative_live_admission_history(tmp_path):
    rollout = _Rollout()
    driver = StreamingDriver(
        [_query(str(index)) for index in range(12)],
        rollout,
        batch_size=4,
        num_generations=2,
        max_steps=3,
        max_staleness=1,
    )
    with driver._lock:
        driver._admit()
        groups = list(driver._groups.values())
        assert len(groups) == 4
        _finish_groups(driver, rollout, groups[:2])
        driver._next_batch()
        _finish_groups(driver, rollout, groups[2:])
        rows, _ = driver._next_batch()
        assert len(rows) == 4
        assert driver._handed == 2
        # Compare admission budgets at the same point, before a background poll advances
        # the source version again. The second delivery is still unacknowledged.
        state = driver.state_dict()
        capacity_at_snapshot = driver._capacity()

    state = _through_checkpoint(state, tmp_path)
    assert state["live"] == 8
    assert state["handed"] == state["consumed_batches"] == 1
    assert state["active_live"] == 4
    assert [query["key"] for query in state["queries"]] == [group.key for group in groups[2:]]
    assert state["policy_version"] == 1
    assert capacity_at_snapshot == 12

    restored_rollout = _Rollout()
    restored = StreamingDriver(
        [],
        restored_rollout,
        batch_size=4,
        num_generations=2,
        max_steps=3,
        max_staleness=1,
    )
    restored.load_state_dict(state)
    assert restored._live == 8
    assert restored._consumed_batches == state["consumed_batches"]
    restored._start()
    assert restored._base_version == state["base_version"]
    assert restored._capacity() == capacity_at_snapshot

    _finish(driver, rollout)
    _finish(restored, restored_rollout)


def test_component_state_persists_raw_query_and_replays_it():
    query = {
        "messages": [
            {"role": "system", "content": "use the calculator"},
            {"role": "user", "content": "2 + 3"},
        ],
        "tools": [{"name": "calculator"}],
    }
    source_rollout = _Rollout()
    source = StreamingDriver([query], source_rollout, batch_size=1, num_generations=1)
    source._admit()

    state = source.state_dict()

    assert state["format"] == "twinkle.streaming-driver.v1"
    assert state["queries"] == [
        {
            "key": "0",
            "row": query,
            "epoch": 0,
        }
    ]
    assert "traj" not in state["queries"][0]
    _finish(source, source_rollout)

    restored_rollout = _Rollout()
    restored = StreamingDriver([], restored_rollout, batch_size=1, num_generations=1)
    restored.load_state_dict(state)

    assert restored._groups["0"].row == query
    assert restored_rollout.calls[0]["messages"] == query["messages"]
    assert restored_rollout.calls[0]["tools"] == query["tools"]
    _finish(restored, restored_rollout)


def test_policy_advance_does_not_delete_an_inflight_tool_query():
    class _Manager:
        def __init__(self):
            self.current = 0

        def version(self):
            return self.current

    manager = _Manager()
    rollout = _Rollout()
    query = {
        "messages": [{"role": "user", "content": "call the search tool"}],
        "tools": [{"name": "search"}],
    }
    driver = StreamingDriver(
        [query],
        rollout,
        batch_size=1,
        num_generations=1,
        checkpoint_manager=manager,
    )
    driver._version = 0
    driver._admit()

    manager.current = 1
    driver._version = 1
    state = driver.state_dict()

    assert driver._groups["0"].row == query
    assert state["queries"][0]["row"] == query
    _finish(driver, rollout)


def test_component_snapshot_does_not_mutate_scheduling_state():
    rollout = _Rollout()
    driver = StreamingDriver(
        [{"messages": [{"role": "user", "content": "one"}]}],
        rollout,
        batch_size=1,
        num_generations=1,
    )
    driver._admit()
    before = (set(driver._groups), driver._live, driver._inflight, dict(driver._counters))
    state = driver.state_dict()

    assert driver._groups.keys() == before[0]
    assert (driver._live, driver._inflight, driver._counters) == before[1:]
    assert state["queries"][0]["row"] == {"messages": [{"role": "user", "content": "one"}]}
    _finish(driver, rollout)


def test_component_state_persists_multimodal_query_and_replays_it(tmp_path):
    query = {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "url": "image://fixture"},
                {"type": "text", "text": "what is this?"},
            ],
        }],
        "pixel_values": torch.arange(6, dtype=torch.float32).reshape(1, 2, 3),
        "images": [{"bytes": b"raw-image", "path": None}],
    }
    source_rollout = _Rollout()
    source = StreamingDriver([query], source_rollout, batch_size=2, num_generations=2)
    source._admit()

    state = source.state_dict()
    # The checkpoint write is what makes the state JSON-safe (tensors go to the safetensors sidecar).
    state = _through_checkpoint(state, tmp_path)

    restored_rollout = _Rollout()
    restored = StreamingDriver([], restored_rollout, batch_size=2, num_generations=2)
    restored.load_state_dict(state)

    assert restored._live == 2
    assert state["live"] == 2
    assert state["active_live"] == 2
    assert torch.equal(restored._groups["0"].row["pixel_values"], query["pixel_values"])
    assert restored._groups["0"].row["images"][0]["bytes"] == b"raw-image"
    assert torch.equal(restored_rollout.calls[0]["pixel_values"], query["pixel_values"])
    _finish(source, source_rollout)
    _finish(restored, restored_rollout)


def _query(text):
    return {"messages": [{"role": "user", "content": text}]}


class _ResumeLoader:
    def __init__(self, epochs, batch_size=2):
        self.epochs = epochs
        self.batch_size = batch_size
        self.epoch = 0
        self.offset = 0
        self.set_epoch_calls = []

    def get_state(self):
        return {"version": 2, "epoch": self.epoch, "offset": self.offset}

    def load_state(self, state):
        self.epoch = int(state["epoch"])
        self.offset = int(state["offset"])
        length = len(self.epochs[self.epoch])
        if self.offset >= length:
            self.epoch += self.offset // length
            self.offset %= length

    def set_epoch(self, epoch):
        self.set_epoch_calls.append(epoch)
        if epoch != self.epoch:
            self.offset = 0
        self.epoch = epoch

    def __iter__(self):
        rows = self.epochs[self.epoch]
        while self.offset < len(rows):
            batch = rows[self.offset:self.offset + self.batch_size]
            self.offset += len(batch)
            yield batch
        self.epoch += 1
        self.offset = 0


def _contents(rows):
    # _iter_rows yields ``(epoch, row)``; the epoch is not part of the comparison here.
    return [row[1]["messages"][0]["content"] for row in rows]


def test_component_state_replays_partial_batch_once_across_snapshots():
    rows = [_query(f"q{index}") for index in range(4)]
    source_rollout = _Rollout()
    source = StreamingDriver(_ResumeLoader([rows]), source_rollout, batch_size=1, num_generations=1)
    source._admit()

    state = source.state_dict()
    assert state["loader_state"]["offset"] == 2
    assert state["pending_rows"] == [[0, rows[1]]]

    restored_rollout = _Rollout()
    restored = StreamingDriver(_ResumeLoader([rows]), restored_rollout, batch_size=1, num_generations=1)
    restored.load_state_dict(state)
    consecutive_state = restored.state_dict()
    assert consecutive_state["pending_rows"] == [[0, rows[1]]]

    second_rollout = _Rollout()
    second = StreamingDriver(_ResumeLoader([rows]), second_rollout, batch_size=1, num_generations=1)
    second.load_state_dict(consecutive_state)
    assert _contents(second._iter_rows()) == ["q1", "q2", "q3"]

    _finish(source, source_rollout)
    _finish(restored, restored_rollout)
    _finish(second, second_rollout)


def test_epoch_end_replays_pending_before_the_restored_epoch():
    epochs = [[_query("old-0"), _query("old-1")], [_query("new-0"), _query("new-1")]]
    source_rollout = _Rollout()
    source = StreamingDriver(
        _ResumeLoader(epochs), source_rollout, batch_size=1, num_generations=1, num_epochs=2)
    source._admit()
    state = source.state_dict()

    restored_loader = _ResumeLoader(epochs)
    restored_rollout = _Rollout()
    restored = StreamingDriver(restored_loader, restored_rollout, batch_size=1, num_generations=1, num_epochs=2)
    restored.load_state_dict(state)

    assert (restored_loader.epoch, restored_loader.offset) == (1, 0)
    assert _contents(restored._iter_rows()) == ["old-1", "new-0", "new-1"]
    assert restored_loader.set_epoch_calls == []
    _finish(source, source_rollout)
    _finish(restored, restored_rollout)


def _deliver(driver, rollout, key):
    """Finish the in-flight group ``key`` and hand out the delivery it completes (under the caller's lock)."""
    text = driver._groups[key].row["messages"][0]["content"]
    _finish_groups(driver, rollout, [driver._groups[key]])
    rows, facts = driver._next_batch()
    assert [row["messages"][0]["content"] for row in rows] == [text]
    return facts


def _epoch_driver(epochs, rollout):
    """A driver whose admission window holds three groups of one row: one admission crosses an epoch end."""
    return StreamingDriver(
        _ResumeLoader(epochs), rollout, batch_size=1, num_generations=1, num_epochs=2, max_staleness=2)


def test_epoch_end_is_reported_once_when_the_last_group_of_the_epoch_is_delivered():
    epochs = [[_query("e0-0"), _query("e0-1")], [_query("e1-0"), _query("e1-1"), _query("e1-2")]]
    rollout = _Rollout()
    driver = _epoch_driver(epochs, rollout)
    with driver._lock:
        # The window draws the first epoch in full and crosses into the second one: drawing the
        # row after the epoch's last one closes the cursor on the epoch.
        driver._admit()
        assert [group.epoch for group in driver._groups.values()] == [0, 0, 1]
        assert driver._epoch_closed == 0
        # A group of the closed epoch still in flight holds the epoch end back.
        assert _deliver(driver, rollout, "0").get("epoch_end") is None
        assert _deliver(driver, rollout, "2").get("epoch_end") is None
        # The epoch's last group hands out the epoch end, once.
        assert _deliver(driver, rollout, "1")["epoch_end"] == 0
        # The next group does not report it again; the last epoch's last group reports that epoch once.
        driver._admit()
        assert _deliver(driver, rollout, "3").get("epoch_end") is None
        driver._admit()
        assert _deliver(driver, rollout, "4")["epoch_end"] == 1
        assert driver._exhausted
        assert driver.state_dict()["epoch_closed"] is None
    _finish(driver, rollout)


def test_epoch_end_is_reported_once_when_the_last_group_of_the_epoch_is_dropped():
    epochs = [[_query("e0-0"), _query("e0-1")], [_query("e1-0")]]
    rollout = _Rollout()
    driver = _epoch_driver(epochs, rollout)
    with driver._lock:
        driver._admit()
        driver._drop_group(driver._groups["1"])
        # The next epoch's group goes out first and does not report anything.
        assert _deliver(driver, rollout, "2").get("epoch_end") is None
        # A dropped group is gone: it does not hold the epoch end back.
        assert _deliver(driver, rollout, "0")["epoch_end"] == 0
    _finish(driver, rollout)


def test_epoch_end_survives_a_resume_with_the_epoch_of_every_query(tmp_path):
    epochs = [[_query("e0-0"), _query("e0-1")], [_query("e1-0")]]
    rollout = _Rollout()
    driver = _epoch_driver(epochs, rollout)
    with driver._lock:
        driver._admit()
        state = _through_checkpoint(driver.state_dict(), tmp_path)
        assert state["epoch_closed"] == 0
        assert [query["epoch"] for query in state["queries"]] == [0, 0, 1]
    _finish(driver, rollout)

    restored_rollout = _Rollout()
    restored = _epoch_driver(epochs, restored_rollout)
    restored.load_state_dict(state)
    with restored._lock:
        assert [group.epoch for group in restored._groups.values()] == [0, 0, 1]
        assert _deliver(restored, restored_rollout, "0").get("epoch_end") is None
        assert _deliver(restored, restored_rollout, "2").get("epoch_end") is None
        assert _deliver(restored, restored_rollout, "1")["epoch_end"] == 0
    _finish(restored, restored_rollout)


def test_v1_component_state_resumes_nonzero_loader_epoch():
    loader = _ResumeLoader([[_query("old")], [_query("new-0"), _query("new-1")]])
    driver = StreamingDriver(loader, _Rollout(), batch_size=1, num_generations=1, num_epochs=2)
    driver.load_state_dict({
        "format": "twinkle.streaming-driver.v1",
        "handed": 1,
        "prompts_drawn": 1,
        "policy_version": 0,
        "loader_state": {"version": 2, "epoch": 1, "offset": 1},
        "queries": [],
    })

    assert _contents(driver._iter_rows()) == ["new-1"]
    assert loader.set_epoch_calls == []
    driver.close()


def test_plain_iterable_resume_does_not_duplicate_pending_rows():
    batches = [[_query("q0"), _query("q1")], [_query("q2")]]
    source_rollout = _Rollout()
    source = StreamingDriver(batches, source_rollout, batch_size=1, num_generations=1)
    source._admit()
    state = source.state_dict()

    restored_rollout = _Rollout()
    restored = StreamingDriver(batches, restored_rollout, batch_size=1, num_generations=1)
    restored.load_state_dict(state)

    assert _contents(restored._iter_rows()) == ["q1", "q2"]
    _finish(source, source_rollout)
    _finish(restored, restored_rollout)


def test_completed_max_steps_restore_submits_no_rollout_and_ends_cleanly():
    rollout = _Rollout()
    driver = StreamingDriver([], rollout, batch_size=1, num_generations=1, max_steps=1)
    driver.load_state_dict({
        "format": "twinkle.streaming-driver.v1",
        "handed": 1,
        "prompts_drawn": 1,
        "policy_version": 0,
        "loader_state": None,
        "queries": [{"key": "0", "row": _query("done")}],
    })

    assert rollout.calls == []
    assert driver._next_batch() is None
    driver.close()


def test_mid_batch_checkpoint_without_a_trained_count_replays_the_whole_delivery(tmp_path):
    """A caller that reports no trained rows gets the delivery replayed in full, not dropped."""
    rollout = _Rollout()
    driver = StreamingDriver(
        [_query(str(index)) for index in range(12)],
        rollout,
        batch_size=4,
        num_generations=2,
        max_steps=2,
        max_staleness=1,
    )
    with driver._lock:
        driver._admit()
    groups = list(driver._groups.values())
    _finish_groups(driver, rollout, groups[:2])
    rows, _ = driver._next_batch()
    assert len(rows) == 4

    state = _through_checkpoint(driver.state_dict(), tmp_path)
    assert state['handed'] == 0
    assert state['consumed_batches'] == 0
    assert state['replay_skip_rows'] == 0
    assert len(state['unacked_keys']) == 2
    assert len(state['queries']) == 4

    restored_rollout = _Rollout()
    restored = StreamingDriver(
        [],
        restored_rollout,
        batch_size=4,
        num_generations=2,
        max_steps=2,
        max_staleness=1,
    )
    restored.load_state_dict(state)
    assert restored._counters['resumed_queries'] == 4
    assert restored._exhausted is False
    assert restored._live == 8
    assert len(restored_rollout.calls) == 8

    _finish_groups(restored, restored_rollout, list(restored._groups.values()))
    rows, facts = restored._next_batch()
    assert len(rows) == 4
    assert facts['num_rows'] == 4
    assert restored._handed == 1

    _finish(driver, rollout)
    _finish(restored, restored_rollout)


def test_mid_batch_checkpoint_hands_out_only_the_untrained_rows(tmp_path):
    """The trainer reports the rows it trained; the replayed delivery skips exactly those."""
    rollout = _Rollout()
    driver = StreamingDriver(
        [_query(str(index)) for index in range(12)],
        rollout,
        batch_size=4,
        num_generations=2,
        max_steps=2,
        max_staleness=1,
    )
    with driver._lock:
        driver._admit()
    groups = list(driver._groups.values())
    _finish_groups(driver, rollout, groups[:2])
    driver._next_batch()

    state = _through_checkpoint(driver.state_dict(trained_rows=2), tmp_path)
    assert state['replay_skip_rows'] == 2
    # The replayed batch is handed out again, so the snapshot must not count it as handed.
    assert state['handed'] == 0

    restored_rollout = _Rollout()
    restored = StreamingDriver(
        [],
        restored_rollout,
        batch_size=4,
        num_generations=2,
        max_steps=2,
        max_staleness=1,
    )
    restored.load_state_dict(state)
    _finish_groups(restored, restored_rollout, list(restored._groups.values()))
    rows, facts = restored._next_batch()
    assert len(rows) == 2
    assert facts['num_rows'] == 2
    assert len(facts['prompt_lengths']) == 2
    assert len(facts['episode_ids']) == 2
    assert restored._handed == 1

    # The next delivery is a fresh, whole batch: the skip is one-shot.
    with restored._lock:
        restored._admit()
    _finish_groups(restored, restored_rollout, list(restored._groups.values()))
    rows, facts = restored._next_batch()
    assert len(rows) == 4
    assert facts['num_rows'] == 4
    _finish(driver, rollout)
    _finish(restored, restored_rollout)


def test_batch_tail_checkpoint_does_not_replay_the_trained_delivery(tmp_path):
    """A save at a batch tail: the whole delivery was trained and is dropped, not trained twice."""
    rollout = _Rollout()
    driver = StreamingDriver(
        [_query(str(index)) for index in range(12)],
        rollout,
        batch_size=4,
        num_generations=2,
        max_steps=2,
        max_staleness=1,
    )
    with driver._lock:
        driver._admit()
    groups = list(driver._groups.values())
    _finish_groups(driver, rollout, groups[:2])
    driver._next_batch()

    state = _through_checkpoint(driver.state_dict(trained_rows=4), tmp_path)
    assert state['replay_skip_rows'] == 4
    assert state['handed'] == 1

    restored_rollout = _Rollout()
    restored = StreamingDriver(
        [],
        restored_rollout,
        batch_size=4,
        num_generations=2,
        max_steps=2,
        max_staleness=1,
    )
    restored.load_state_dict(state)
    # The dropped delivery's queries (0, 1) are neither replayed nor kept in the admission window;
    # the other in-flight queries are, and the dropped rows stay in the cumulative history.
    assert sorted(restored._groups) == ['2', '3']
    assert restored._counters['resumed_queries'] == 2
    assert restored._live == 8
    assert len(restored_rollout.calls) == 4
    assert restored._exhausted is False
    assert restored._replay_skip_rows == 0

    _finish_groups(restored, restored_rollout, list(restored._groups.values()))
    rows, facts = restored._next_batch()
    assert len(rows) == 4
    assert facts['num_rows'] == 4
    assert restored._handed == 2

    _finish(driver, rollout)
    _finish(restored, restored_rollout)


def test_trained_rows_are_recorded_only_while_a_delivery_is_unacknowledged(tmp_path):
    """Without an unacknowledged delivery the trainer's offset is not a replay instruction."""
    rollout = _Rollout()
    driver = StreamingDriver([], rollout, batch_size=4, num_generations=2, max_steps=1)
    state = _through_checkpoint(driver.state_dict(trained_rows=2), tmp_path)
    assert state['replay_skip_rows'] == 0
    assert state['unacked_keys'] == []
    driver.close()


def test_acknowledged_delivery_leaves_the_snapshot():
    rollout = _Rollout()
    driver = StreamingDriver(
        [_query(str(index)) for index in range(12)],
        rollout,
        batch_size=4,
        num_generations=2,
        max_steps=2,
        max_staleness=1,
    )
    with driver._lock:
        driver._admit()
    groups = list(driver._groups.values())
    _finish_groups(driver, rollout, groups[:2])
    driver._next_batch()
    first = {query['key'] for query in driver.state_dict()['queries']}
    assert len(first) == 4

    _finish_groups(driver, rollout, groups[2:])
    driver._next_batch()
    second = driver.state_dict()
    assert second['consumed_batches'] == 1
    # The delivery is unacknowledged and no trained count is reported, so the resume replays it and
    # the snapshot does not count it as handed.
    assert second['handed'] == 1
    assert second['unacked_keys'] == [group.key for group in groups[2:]]
    assert driver.state_dict(trained_rows=4)['handed'] == 2
    keys = {query['key'] for query in second['queries']}
    assert keys == {group.key for group in groups[2:]}
    _finish(driver, rollout)

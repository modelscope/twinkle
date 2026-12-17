# Copyright (c) ModelScope Contributors. All rights reserved.
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Condition
import time

from twinkle_agentic.async_rl.streaming_driver import StreamingDriver
from twinkle_agentic.rollout.multi_turn import RolloutStatus


class _ControlledRollout:
    def __init__(self):
        self.condition = Condition()
        self.pending = {}

    def step(self, traj, *, episode_id, session_wait):
        future = Future()
        with self.condition:
            self.pending[episode_id] = (traj, future)
            self.condition.notify_all()
        return future

    def stop(self, traj, *, episode_id):
        return None

    def wait_for(self, count):
        with self.condition:
            assert self.condition.wait_for(lambda: len(self.pending) >= count, timeout=5)
            return list(self.pending)

    def finish(self, episode_id):
        with self.condition:
            traj, future = self.pending.pop(episode_id)
            self.condition.notify_all()
        future.set_result(([traj], RolloutStatus(episode_id=episode_id, done=True, turns=1)))


def _orm(trajs):
    future = Future()
    future.set_result([1.0])
    return future


def test_streaming_driver_hands_complete_group_chunks_into_one_step():
    rollout = _ControlledRollout()
    driver = StreamingDriver(
        [[{'prompt': 0}, {'prompt': 1}]],
        rollout,
        batch_size=4,
        num_generations=2,
        max_steps=1,
        orms=[_orm],
        streaming=True,
    )
    with ThreadPoolExecutor(1) as pool:
        iterator = iter(driver)
        first_future = pool.submit(next, iterator)
        try:
            rollout.wait_for(4)
            groups = list(driver._groups.values())
            first_group = groups[0]
            for episode in first_group.members:
                rollout.finish(episode.episode_id)
            first_rows, first_facts = first_future.result(timeout=5)
            assert len(first_rows) == 2
            assert len({row['group_key'] for row in first_rows}) == 1
            assert first_facts['streaming'] is True
            assert first_facts['streaming_final'] is False
            assert first_facts['streaming_chunk_groups'] == 1
            assert first_facts['streaming_step_groups'] == 2
            assert driver.stats()['handed'] == 0

            second_group = groups[1]
            for episode in second_group.members:
                rollout.finish(episode.episode_id)
            second_rows, second_facts = next(iterator)
            assert len(second_rows) == 2
            assert len({row['group_key'] for row in second_rows}) == 1
            assert second_facts['streaming_final'] is True
            assert second_facts['streaming_chunk'] == 1
            assert second_facts['streaming_step_rows'] == 4
            assert driver.stats()['handed'] == 1
            assert driver.stats()['streaming_chunks'] == 2
            try:
                driver.state_dict()
            except RuntimeError as exc:
                assert 'commit_streaming_step()' in str(exc)
            else:
                raise AssertionError('state_dict must wait for an explicit commit after streaming_final')
            assert list(iterator) == []
            state = driver.state_dict()
            assert state['handed'] == 1
        finally:
            driver.close(timeout=5)


def test_streaming_driver_starts_with_the_first_complete_group():
    rollout = _ControlledRollout()
    driver = StreamingDriver(
        [[{'prompt': index} for index in range(4)]],
        rollout,
        batch_size=4,
        max_steps=1,
        orms=[_orm],
        streaming=True,
    )
    with ThreadPoolExecutor(1) as pool:
        iterator = iter(driver)
        first_future = pool.submit(next, iterator)
        try:
            rollout.wait_for(4)
            groups = list(driver._groups.values())
            rollout.finish(groups[0].members[0].episode_id)
            first_rows, first_facts = first_future.result(timeout=5)
            assert len(first_rows) == 1
            assert first_facts['streaming_final'] is False

            second_future = pool.submit(next, iterator)
            rollout.finish(groups[1].members[0].episode_id)
            rollout.finish(groups[2].members[0].episode_id)
            rollout.finish(groups[3].members[0].episode_id)
            second_rows, second_facts = second_future.result(timeout=5)
            assert len(second_rows) == 3
            assert second_facts['streaming_final'] is True
            assert second_facts['streaming_chunk'] == 1
        finally:
            driver.close(timeout=5)


def test_streaming_driver_uses_quarter_floor_for_large_targets():
    rollout = _ControlledRollout()
    driver = StreamingDriver(
        [[{'prompt': index} for index in range(8)]],
        rollout,
        batch_size=8,
        max_steps=1,
        orms=[_orm],
        streaming=True,
    )
    with ThreadPoolExecutor(1) as pool:
        iterator = iter(driver)
        first_future = pool.submit(next, iterator)
        try:
            rollout.wait_for(8)
            groups = list(driver._groups.values())
            rollout.finish(groups[0].members[0].episode_id)
            time.sleep(0.1)
            assert not first_future.done()

            rollout.finish(groups[1].members[0].episode_id)
            first_rows, first_facts = first_future.result(timeout=5)
            assert len(first_rows) == 2
            assert first_facts['streaming_final'] is False

            second_future = pool.submit(next, iterator)
            for group in groups[2:]:
                rollout.finish(group.members[0].episode_id)
            second_rows, second_facts = second_future.result(timeout=5)
            assert len(second_rows) == 6
            assert second_facts['streaming_final'] is True
            assert second_facts['streaming_chunk'] == 1
        finally:
            driver.close(timeout=5)


def test_streaming_driver_abort_after_final_delivery_restores_the_whole_target():
    rollout = _ControlledRollout()
    driver = StreamingDriver(
        [[{'prompt': 0}, {'prompt': 1}]],
        rollout,
        batch_size=2,
        max_steps=1,
        orms=[_orm],
        streaming=True,
    )
    with ThreadPoolExecutor(1) as pool:
        iterator = iter(driver)
        first_future = pool.submit(next, iterator)
        try:
            rollout.wait_for(2)
            groups = list(driver._groups.values())
            rollout.finish(groups[0].members[0].episode_id)
            first_rows, first_facts = first_future.result(timeout=5)
            assert len(first_rows) == 1
            assert first_facts['streaming_final'] is False

            rollout.finish(groups[1].members[0].episode_id)
            final_rows, final_facts = next(iterator)
            assert len(final_rows) == 1
            assert final_facts['streaming_final'] is True
            assert driver.stats()['handed'] == 1

            driver.abort_streaming_step()
            assert driver.stats()['handed'] == 0
            assert driver.stats()['ready_rows'] == 2
            replayed = pool.submit(next, iterator).result(timeout=5)
            assert len(replayed[0]) == 2
            assert replayed[1]['streaming_final'] is True
            assert driver.stats()['handed'] == 1
        finally:
            driver.close(timeout=5)

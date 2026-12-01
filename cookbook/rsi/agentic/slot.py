# Copyright (c) ModelScope Contributors. All rights reserved.
"""Build optional world-backed, profiled RSI slots.

TWINKLE_WORLD_ROOT selects a loaded host world. TWINKLE_RSI_PROFILES is a
comma-separated rotation; otherwise TWINKLE_TOPIC_AFFINITIES enables the
host-supported rotation. RsiChallenger selects the profile for each group.
"""
import os
import threading
from typing import Any, List, Optional, Sequence

from cookbook.rsi.agentic.profiles import ProfiledEnvMixin, default_profile_registry
from cookbook.rsi.agentic.topic_profile import TopicProfiles
from cookbook.rsi.agentic.world import HostWorld, WorldToolsMixin
from twinkle_agentic.envs import AgentEnv, Env, LocalEnv
from twinkle_agentic.envs.base import NoSlot, SessionNotFound

__all__ = ['build_slot_envs', 'configured_profiles', 'configured_world', 'SlotPool']


def configured_world() -> Optional[HostWorld]:
    """Load and validate the configured world, or return None."""
    root = os.environ.get('TWINKLE_WORLD_ROOT', '')
    if not root:
        return None
    world = HostWorld(root)
    world.load()
    return world


def _validate_profiles(profile_ids):
    registry = default_profile_registry()
    for profile_id in profile_ids:
        profile = registry.get(profile_id)
        if not profile.available or not profile.enabled_for_new_tasks:
            raise ValueError(f'profile {profile_id!r} is unavailable or retired')
    return registry


def configured_profiles(topic_profiles=None) -> List[str]:
    """Return validated IDs; an explicit list takes precedence over auto rotation."""
    ids = [part.strip() for part in os.environ.get('TWINKLE_RSI_PROFILES', '').split(',') if part.strip()]
    if not ids and os.environ.get('TWINKLE_TOPIC_AFFINITIES', ''):
        ids = list((topic_profiles if topic_profiles is not None else TopicProfiles()).rotation())
    if ids:
        _validate_profiles(ids)
    return ids


def build_slot_envs(*,
                    num_envs: int,
                    sandbox_template: str = '',
                    sandbox_api_url: Optional[str] = None,
                    sandbox_timeout: int = 300,
                    workspace_root: str = '/tmp/twinkle_rsi_slots',
                    pre_tool_call: Any = None,
                    world: Optional[HostWorld] = None,
                    profile_ids: Sequence[str] = (),
                    command_timeout: int = 120) -> List[Env]:
    """Build one environment per job, sharing data but isolating episode state."""
    registry = _validate_profiles(profile_ids) if profile_ids else None
    mixins = ()
    if registry is not None:
        mixins += (ProfiledEnvMixin, )
    if world is not None:
        mixins += (WorldToolsMixin, )
    envs = []
    for index in range(num_envs):
        profile = registry.get(profile_ids[index % len(profile_ids)]) if registry is not None else None
        kwargs = {}
        if world is not None:
            db_enabled = bool(set(profile.allowed_tools) & {'db_query', 'db_schema'}) if profile else world.db_enabled
            kwargs.update(world=world.fork(db_enabled=db_enabled), release_world_on_close=True)
        if registry is not None:
            kwargs['profiles'] = registry
        if sandbox_template:
            env_class = AgentEnv
            kwargs.update(
                template=sandbox_template,
                api_url=sandbox_api_url or None,
                sandbox_timeout=sandbox_timeout,
                command_timeout=command_timeout,
                metadata={
                    'run': 'rsi_grpo',
                    'slot': str(index)
                })
            if pre_tool_call is not None:
                kwargs['pre_tool_call'] = pre_tool_call
        else:
            env_class = LocalEnv
            kwargs.update(root=os.path.join(workspace_root, f'slot_{index}'), command_timeout=command_timeout)
        slot_class = type(f'RsiSlot{index}', mixins + (env_class, ), {}) if mixins else env_class
        try:
            env = slot_class(**kwargs)
            envs.append(env)
            if profile is not None:
                # Selects the slot's profile; the setup manifest runs per episode,
                # in ProfiledEnvMixin._open, when the episode's workspace exists.
                env.switch_profile(profile.profile_id)
        except Exception:
            for previous in envs:
                previous.shutdown()
            raise
    return envs


class SlotPool(Env):
    """Present a pool of slot envs as the one session-based Env a caller holds.

    The session rewrite made one Env serve many episodes; the RSI pool still
    builds one env per concurrent job (its own root, profile and world fork).
    This router keeps that pool usable under the single-env challenger: each
    episode is assigned a slot round-robin at ``reset`` and every later call of
    that episode reaches the same slot. Driver-side only -- the slots themselves
    remain the (possibly remote) components doing the work.
    """

    def __init__(self, slots: Sequence[Env]):
        slots = list(slots)
        if not slots:
            raise ValueError('a slot pool needs at least one environment')
        super().__init__(max_sessions=sum(getattr(slot, '_max_sessions', 1) for slot in slots))
        self._slots = slots
        self._episode_slot: dict = {}
        self._pool_lock = threading.Lock()
        self._cursor = 0
        self._last_slot = slots[0]

    def _open(self, trajectory):
        raise NotImplementedError('SlotPool routes episodes to its slots; it opens none itself')

    def _step(self, state, tool_name, arguments):
        raise NotImplementedError('SlotPool routes episodes to its slots; it steps none itself')

    def reset(self, episode_id: str, traj=None, wait=None):
        with self._pool_lock:
            slot = self._slots[self._cursor % len(self._slots)]
            self._cursor += 1
        result = slot.reset(episode_id, traj, wait=wait)
        if isinstance(result, NoSlot):
            return result
        with self._pool_lock:
            self._episode_slot[episode_id] = slot
            self._last_slot = slot
        return result

    def _slot_for(self, episode_id: str) -> Env:
        with self._pool_lock:
            slot = self._episode_slot.get(episode_id)
        if slot is None:
            raise SessionNotFound(f'SlotPool: no open session for episode {episode_id!r}.')
        return slot

    def step(self, episode_id: str, tool_name: str, arguments=None):
        return self._slot_for(episode_id).step(episode_id, tool_name, arguments)

    def step_batch(self, episode_id: str, calls):
        return self._slot_for(episode_id).step_batch(episode_id, calls)

    def run_script(self, episode_id: str, source: str, interpreter: str = 'python', timeout=None, cap_memory=True):
        return self._slot_for(episode_id).run_script(episode_id, source, interpreter, timeout, cap_memory)

    def workspace(self, episode_id: str):
        return self._slot_for(episode_id).workspace(episode_id)

    def snapshot(self, episode_id: str):
        return self._slot_for(episode_id).snapshot(episode_id)

    def close(self, episode_id: str):
        with self._pool_lock:
            slot = self._episode_slot.pop(episode_id, None)
        if slot is None:
            return None
        return slot.close(episode_id)

    def tools(self):
        # The rollout reads the tool list once, after the first reset; the slot
        # that opened that episode is the one whose vocabulary it advertises.
        with self._pool_lock:
            return self._last_slot.tools()

    def shutdown(self):
        for slot in self._slots:
            slot.shutdown()
        with self._pool_lock:
            self._episode_slot.clear()

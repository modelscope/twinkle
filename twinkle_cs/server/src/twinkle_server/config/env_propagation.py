# Copyright (c) ModelScope Contributors. All rights reserved.
import os

from .telemetry import TELEMETRY_WORKER_ENV_KEYS

CHECKPOINT_STORAGE_LIMIT_ENV = 'TWINKLE_CHECKPOINT_STORAGE_LIMIT_BYTES'
CHECKPOINT_SCRATCH_DIR_ENV = 'TWINKLE_CHECKPOINT_SCRATCH_DIR'
CHECKPOINT_SCRATCH_SAVE_RESERVE_ENV = 'TWINKLE_CHECKPOINT_SCRATCH_SAVE_RESERVE_GB'
CHECKPOINT_SCRATCH_SAVE_RESERVE_DEFAULT_GB = 4

SHARED_WORKER_ENV_KEYS: tuple[str, ...] = (
    'TWINKLE_STATE_RAY_NAMESPACE',
    *TELEMETRY_WORKER_ENV_KEYS,
    'TWINKLE_TELEMETRY_USER_ID_KEY',
    'TWINKLE_MODEL_ID_ALIASES',
    'TWINKLE_TRUST_REMOTE_CODE',
    CHECKPOINT_STORAGE_LIMIT_ENV,
    # ``TWINKLE_WORKER_SETUP_HOOK`` is deliberately NOT here: the job-level env must stay clean of
    # the hook TARGET. Ray only honours ``worker_process_setup_hook`` at job level, so the no-op-safe
    # hook runs in EVERY worker including Serve's proxy/controller; those read the target from env,
    # find nothing, and return before importing anything. Application workers get the target via
    # ``build_worker_env_vars()`` (per-actor ``runtime_env.env_vars``), which Ray merges into the
    # worker process env -- putting the target in the job-level env instead made the proxy import the
    # full framework (swift -> torch -> vllm, tens of seconds) and blow its 30s readiness budget.
    # Must reach both the Serve replica runtime env and the training workers' env:
    # server-side perf instruments and twinkle's timing gate each read it in their own runtime.
    'TWINKLE_PERF',
)

PERSISTENCE_ENV_KEYS: tuple[str, ...] = (
    'TWINKLE_PERSISTENCE_MODE',
    'TWINKLE_PERSISTENCE_REDIS_URL',
    'TWINKLE_PERSISTENCE_KEY_PREFIX',
)

# actor_name is a per-process cache key and is excluded from worker policy.
SERVER_STATE_ENV_KEYS: tuple[str, ...] = (
    'TWINKLE_SERVER_STATE_EXPIRATION_TIMEOUT',
    'TWINKLE_SERVER_STATE_CLEANUP_INTERVAL',
    'TWINKLE_SERVER_STATE_PER_TOKEN_MODEL_LIMIT',
    'TWINKLE_SERVER_STATE_METRICS_UPDATE_INTERVAL',
)

EXPLICIT_PROCESS_ENV_KEYS = (
    'PYTHONPATH',
    'TWINKLE_DEFAULT_SAVE_DIR',
    'TMPDIR',
    'OMP_NUM_THREADS',
    CHECKPOINT_SCRATCH_DIR_ENV,
    CHECKPOINT_SCRATCH_SAVE_RESERVE_ENV,
)


def build_shared_env_vars() -> dict[str, str]:
    return {key: os.environ[key] for key in SHARED_WORKER_ENV_KEYS if key in os.environ}


def build_persistence_env_vars() -> dict[str, str]:
    return {key: os.environ[key] for key in PERSISTENCE_ENV_KEYS if key in os.environ}


def build_server_state_env_vars() -> dict[str, str]:
    return {key: os.environ[key] for key in SERVER_STATE_ENV_KEYS if key in os.environ}


def build_propagated_env_vars() -> dict[str, str]:
    merged: dict[str, str] = {}
    merged.update(build_shared_env_vars())
    merged.update(build_persistence_env_vars())
    merged.update(build_server_state_env_vars())
    return merged


def build_worker_env_vars() -> dict[str, str]:
    """Policy plus the explicit process settings shared by launcher and resource owners.

    Carries the worker setup hook TARGET (``TWINKLE_WORKER_SETUP_HOOK``): these env vars ride each
    application/training worker's per-actor ``runtime_env.env_vars``, which Ray merges into the
    worker process env -- so ``run_worker_setup_hook`` (installed job-level, harmless when the
    target is absent) resolves and runs the real registrations ONLY in these workers. See the
    ``SHARED_WORKER_ENV_KEYS`` comment for why the target must not ride the job-level env.
    """
    from twinkle.utils.loader import WORKER_SETUP_HOOK_ENV

    env = build_propagated_env_vars()
    if WORKER_SETUP_HOOK_ENV in os.environ:
        env[WORKER_SETUP_HOOK_ENV] = os.environ[WORKER_SETUP_HOOK_ENV]
    for key in EXPLICIT_PROCESS_ENV_KEYS:
        if key in os.environ:
            env.setdefault(key, os.environ[key])
    return env

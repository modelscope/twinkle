# Copyright (c) ModelScope Contributors. All rights reserved.
"""Hand a local ms-agent config to the sandbox that will read it.

``MsAgent`` runs ``ms-agent run`` inside the episode's ``Env`` session, so a path
that exists only on the training host is not visible there. A local file is
embedded into the command that installs the agent; a config directory or hub id
is left to the agent and must already be reachable from the sandbox.
"""
from __future__ import annotations

import base64
import logging
import shlex
from pathlib import Path

logger = logging.getLogger(__name__)

#: Stable path inside the sandbox. One agent runs per episode, so it need not be unique.
SANDBOX_CONFIG_PATH = '/tmp/twinkle-rsi-agent.yaml'


def agent_config_for_sandbox(config: str) -> tuple[str, str | None]:
    """Return ``(config, install)`` for :class:`~twinkle_agentic.harness.MsAgent`.

    ``config`` is what ``ms-agent run --config`` should receive. A relative local
    path is resolved against the checkout first, so the default
    ``cookbook/rsi/agentic/rsi_agent.yaml`` also works when the entry point is run
    from another directory. A non-file (directory or hub id) is passed through;
    a local directory additionally logs that it was not staged into the sandbox.
    """
    path = Path(config).expanduser()
    if not path.is_absolute():
        candidate = Path(__file__).resolve().parents[2] / path
        if candidate.exists():
            path = candidate
    if path.is_dir():
        logger.warning('RSI_AGENT_CONFIG %r is a local directory and is passed through unchanged; '
                       'it must already be reachable inside the sandbox. Only a single local '
                       'file is staged into the episode sandbox.', config)
        return config, None
    if not path.is_file():
        return config, None
    payload = base64.b64encode(path.read_bytes()).decode('ascii')
    install = f'printf %s {shlex.quote(payload)} | base64 -d > {shlex.quote(SANDBOX_CONFIG_PATH)}'
    return SANDBOX_CONFIG_PATH, install

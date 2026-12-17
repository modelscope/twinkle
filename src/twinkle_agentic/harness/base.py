# Copyright (c) ModelScope Contributors. All rights reserved.
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal

from twinkle.data_format import Trajectory

if TYPE_CHECKING:
    from typing import Any, Dict, List, Optional


def default_task_text(trajectory: Trajectory) -> str:
    """The prompt flattened to one string; keeps system and user messages in order, since CLI agents bring their own
    system prompt.
    """
    parts = [
        str(message['content']) for message in (trajectory.get('messages') or [])
        if message.get('role') in ('system', 'user') and message.get('content')
    ]
    if not parts:
        raise ValueError('cannot build a task for an external agent: the trajectory has no '
                         'system or user message to send. Override CliAgent.task for a prompt '
                         'that lives somewhere else.')
    return '\n\n'.join(parts)


class CliAgent(ABC):
    """How to run one agent program on one task; nothing about training.

    Attributes:
        protocol: which OpenAI protocol the program speaks -- ``'chat'``
            (``/v1/chat/completions``) or ``'responses'`` (``/v1/responses``).
        timeout: seconds before the program is killed; the only bound on an episode.
    """

    protocol: Literal['chat', 'responses'] = 'chat'
    timeout: float = 1800.0

    def echo_fold(self, text: str) -> str:
        """How the agent's echo of a continued turn relates to the pieces we sent; default is raw concatenation.

        An agent that rewrites stored messages before sending must override this with the same
        rewrite, so the rollout recognises continuations instead of reading a rewritten history.
        """
        return text

    def task(self, trajectory: Trajectory) -> str:
        """The text handed to the agent; defaults to :func:`default_task_text`."""
        return default_task_text(trajectory)

    def noise_reply(self, messages: 'List[Dict[str, Any]]', tools: 'List[Dict[str, Any]]',
                    params: 'Dict[str, Any]') -> 'Optional[Dict[str, Any]]':
        """Answer one bookkeeping request (ping/handshake/probe) verbatim instead of as a generation.

        Return the complete reply dict (``message`` / ``finish_reason`` / ``usage``) to record
        it masked with no sampling; ``None`` (default) serves the request as a generation.

        Args:
            messages: the request's messages, chat shape.
            tools: the request's tool declarations.
            params: the request's decoding overrides.
        """
        return None

    @abstractmethod
    def command(self, *, task: str, base_url: str, api_key: str, workspace: str) -> str:
        """The shell command that runs the agent to completion on ``task``; it must exit when the agent is done.

        Args:
            task: the task, as text. The agent's only input.
            base_url: an OpenAI-compatible endpoint serving the training policy;
                must be what the agent actually calls.
            api_key: API key doubling as this episode's identity; the agent must
                keep sending it or its requests land in no episode.
            workspace: the directory to work in, or ``''`` when the env keeps none.
        """

# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Callable

from urllib3.util import Timeout

from twinkle import get_logger
from twinkle.protocol.types.lifecycle import TaskEnvelope
from twinkle.protocol.types.model import AdapterRequest
from twinkle_client._future import resolve
from twinkle_client.exceptions import TwinkleHTTPError

logger = get_logger()

#: How long teardown waits for the training releases it can still confirm.
RELEASE_TIMEOUT_SECONDS = 5.0


@dataclass
class _TrainingRelease:
    url: str
    body: AdapterRequest
    forget: Callable[[], None]

    def submit(self, transport, *, missing_ok=False, **request_options):
        try:
            response = transport.post_model(self.url, self.body, **request_options)
        except TwinkleHTTPError as error:
            if error.status_code != 404 or error.error_code != 404:
                raise
            self.forget()
            if not missing_ok:
                raise
            return None
        return TaskEnvelope.model_validate(response.json())

    def release_within(self, transport, deadline):
        """Release with what is left of ``deadline`` (monotonic seconds); raises once it has run out.

        The submit only queues the release, so it gets at most a second and the poll the rest.
        """
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f'No time left to release training {self.body.training_id}.')
        self.confirm(self.submit(transport, timeout=Timeout(total=min(1, remaining))), transport, deadline=deadline)

    def confirm(self, response, transport, *, deadline=None):
        if response is not None:
            resolve(response, model_cls=None, transport=transport, deadline=deadline)
            self.forget()


class _TrainingReleases:
    """Managed bindings for one Client transport, shared with its rollout scope."""

    def __init__(self):
        self._lock = Lock()
        self._releases: dict[str, _TrainingRelease] = {}
        self._closing = False

    def add(self, release):
        with self._lock:
            if self._closing:
                raise RuntimeError('Client closed while creating training; the server lease will expire.')
            self._releases[release.body.training_id] = release

    def discard(self, training_id):
        with self._lock:
            self._releases.pop(training_id, None)

    def release_all(self, transport):
        """Rollout scope has drained its work and can retry unconfirmed releases."""
        with self._lock:
            releases = tuple(self._releases.values())
        errors = []
        for release in releases:
            try:
                release.confirm(release.submit(transport, missing_ok=True), transport)
            except BaseException as error:
                errors.append(error)
        if errors:
            raise BaseExceptionGroup('training handle release is unconfirmed', errors)

    def close(self, transport, deadline):
        """Submit before polling so one slow training does not delay other releases."""
        with self._lock:
            self._closing = True
            releases = tuple(self._releases.items())
        pending = []
        for training_id, release in releases:
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            try:
                response = release.submit(transport, missing_ok=True, timeout=Timeout(total=min(1, remaining)))
                pending.append((training_id, release, response))
            except Exception as error:
                logger.debug('Could not submit release for training %s (%s).', training_id, type(error).__name__)
        for training_id, release, response in pending:
            try:
                release.confirm(response, transport, deadline=deadline)
            except Exception as error:
                logger.debug('Could not confirm release for training %s (%s).', training_id, type(error).__name__)
        with self._lock:
            unconfirmed = tuple(self._releases)
            self._releases.clear()
        if unconfirmed:
            logger.warning('Training resource release unconfirmed for %s.', ', '.join(unconfirmed))

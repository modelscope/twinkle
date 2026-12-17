# Copyright (c) ModelScope Contributors. All rights reserved.
import threading
import traceback

from .operations import SequentialOperations, _OperationScope


class RolloutResources:
    """Create a client and release owned resources after rollout work settles.

    Register the rollout and then its driver with ``own_rollout`` (dependents last);
    register Env components with ``own_environment`` before starting them. Exit waits
    for issued operations, drains driver and rollout, shuts down environments, releases
    training handles, then closes the client. Unknown execution or failed closes retain
    their handles and raise; cleanup runs off the caller thread so repeated interrupts
    cannot skip later resources. An interrupted or failed managed call stops subsequent
    managed calls; unscoped clients are unchanged.
    """

    def __init__(self, client_factory, **client_kwargs):
        self.operations = SequentialOperations()
        self._operation_scope = _OperationScope(self.operations, self.close)
        self.client = None
        self._close_client = None
        self._client_factory = client_factory
        self._client_kwargs = client_kwargs
        self._rollouts = []
        self._environments = {}
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._accepting = True
        self._entered = False
        self._closed = False

    def __enter__(self):
        with self._lock:
            if self._entered or not self._accepting:
                raise RuntimeError('resource scope cannot be entered again')
            self._entered = True

        def own_client(client):
            from .manager import TwinkleClient
            if isinstance(client, TwinkleClient):
                if client.transport._operation_scope is not None:
                    raise ValueError('client already belongs to a resource scope')
                client.transport._operation_scope = self._operation_scope

                def close_client():
                    client.transport._training_releases.release_all(client.transport)
                    client._close_transport()

                self._close_client = close_client
            else:
                self._close_client = lambda: client.close()
            self.client = client

        try:
            self.operations.run(self._client_factory, on_result=own_client, **self._client_kwargs)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def own_rollout(self, rollout):
        """Own a rollout or driver. Dependents registered last close first."""
        with self._lock:
            if not self._accepting:
                raise RuntimeError('resource scope is closing')
            if not any(owned is rollout for owned in self._rollouts):
                self._rollouts.append(rollout)
        return rollout

    def own_environment(self, env):
        """Register an Env component; exit shuts it down after the rollout is closed."""
        with self._lock:
            if not self._accepting:
                raise RuntimeError('resource scope is closing')
            self._environments[id(env)] = env
        return env

    def _finish(self, issues):
        def attempt(operation):
            try:
                operation()
            except BaseException as error:
                issues.append(error)
                return False
            return True

        if not attempt(self.operations.close):
            return
        while self._rollouts:
            if not attempt(self._rollouts[-1].close):
                return
            self._rollouts.pop()
        if self._operation_scope.uncertain_errors:
            issues.append(BaseExceptionGroup(
                'remote operation settlement is unconfirmed; environments and client retained',
                self._operation_scope.uncertain_errors))
            return
        with self._lock:
            environments = list(self._environments.values())
        for env in environments:
            def shutdown(env=env):
                env.shutdown()
                with self._lock:
                    self._environments.pop(id(env))

            attempt(shutdown)
        if self.client is not None and attempt(self._close_client):
            self.client = self._close_client = None

    def close(self):
        """Attempt all safe releases, once at a time, despite repeated interrupts."""
        with self._close_lock:
            if self._closed:
                return
            with self._lock:
                self._accepting = False
            issues = []
            cleanup = SequentialOperations()
            try:
                cleanup.run(self._finish, issues)
            except BaseException as error:
                issues.append(error)
            finally:
                try:
                    cleanup.close()
                except BaseException as error:
                    issues.append(error)
            if issues:
                raise BaseExceptionGroup('rollout resource cleanup failed', issues)
            self._closed = True

    def __exit__(self, exc_type, error, tb):
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is None:
                raise
            error.add_note('resource cleanup:\n' + ''.join(traceback.format_exception(cleanup_error)))

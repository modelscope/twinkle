from twinkle_agentic.envs.base import StepResult
from twinkle_agentic.envs.openenv import OpenEnvClient


def client_with_handler(result):
    client = object.__new__(OpenEnvClient)
    client._custom_handlers = {"submit_solution": lambda _session, _arguments: result}
    return client


def test_custom_openenv_handler_can_terminate_episode():
    client = client_with_handler(StepResult(observation="submitted", reward=1.0, done=True))
    result = client._step(object(), "submit_solution", {"code": "pass"})
    assert result == StepResult(observation="submitted", reward=1.0, done=True)


def test_custom_openenv_string_handler_compatibility():
    client = client_with_handler("submitted")
    result = client._step(object(), "submit_solution", {"code": "pass"})
    assert result == StepResult(observation="submitted")

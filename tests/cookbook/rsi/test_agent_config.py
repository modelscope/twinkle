# Copyright (c) ModelScope Contributors. All rights reserved.
"""The local ms-agent config must be handed to the sandbox, not just named to it."""
import base64
import logging
import shlex

from cookbook.rsi.agent_config import SANDBOX_CONFIG_PATH, agent_config_for_sandbox


def test_local_file_is_embedded_for_the_sandbox(tmp_path):
    config = tmp_path / 'agent.yaml'
    text = 'llm:\n  service: openai\n'
    config.write_text(text, encoding='utf-8')

    target, install = agent_config_for_sandbox(str(config))

    assert target == SANDBOX_CONFIG_PATH
    assert install is not None
    parts = shlex.split(install)
    assert parts[:2] == ['printf', '%s']
    assert parts[-2:] == ['>', SANDBOX_CONFIG_PATH]
    assert base64.b64decode(parts[2]).decode() == text


def test_relative_default_resolves_against_the_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    target, install = agent_config_for_sandbox('cookbook/rsi/agentic/rsi_agent.yaml')

    assert target == SANDBOX_CONFIG_PATH
    assert install is not None and 'base64 -d' in install


def test_directory_and_hub_ids_pass_through(tmp_path):
    target, install = agent_config_for_sandbox(str(tmp_path))
    assert target == str(tmp_path)
    assert install is None

    target, install = agent_config_for_sandbox('ms://org/config')
    assert target == 'ms://org/config'
    assert install is None


def test_local_directory_warns_that_it_is_not_staged(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger='cookbook.rsi.agent_config'):
        target, install = agent_config_for_sandbox(str(tmp_path))

    assert target == str(tmp_path)
    assert install is None
    messages = [record.getMessage() for record in caplog.records]
    assert any('local directory' in message and 'passed through unchanged' in message
               for message in messages), messages

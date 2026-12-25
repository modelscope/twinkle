# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI entry point must import with the v5 rollout/harness symbols it uses.

The cookbook is excluded from ruff, and no test executes the entry point's imports,
so a symbol removed by a library refactor (``ExternalRollout``, ``MsAgentHarness``,
...) can leave ``python cookbook/rsi/rsi_grpo.py`` dead without CI noticing. Import
the module in a subprocess: its top-level is configuration only, not training.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_entrypoint_imports_cleanly():
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT / 'src'), env.get('PYTHONPATH'))))
    # The module validates the run configuration at import time. Do not let a
    # developer's RSI_AGENT_* / TWINKLE_* environment turn this smoke test into a
    # configuration failure unrelated to the imports.
    for name in ('RSI_AGENT_CONFIG', 'RSI_AGENT_RUNNER', 'SANDBOX_TEMPLATE',
                 'TWINKLE_KNOWLEDGE_CARDS', 'TWINKLE_TASK_SEEDS', 'TWINKLE_KNOWLEDGE_SEED'):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, '-c', 'import cookbook.rsi.rsi_grpo'],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120)
    assert result.returncode == 0, result.stderr

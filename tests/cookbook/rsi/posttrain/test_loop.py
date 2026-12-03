import json
import pytest
from pathlib import Path

from cookbook.rsi.posttrain.checkpoints import Checkpoints
from cookbook.rsi.posttrain.loop import PostTrainLoop
from twinkle.harness.engine import Harness, atomic_json, digest, file_sha


def model(path):
    path.mkdir()
    atomic_json(path / 'config.json', {})
    (path / 'model.safetensors').write_bytes(b'model fixture')
    return str(path)


class Policy:

    def __init__(self):
        self.calls = []
        self.next = []
        self.closed = 0

    def complete(self, checkpoint, messages, tools):
        self.calls.append(checkpoint)
        calls = self.next
        self.next = []
        return {'checkpoint': checkpoint, 'message': {'role': 'assistant', 'content': '', 'tool_calls': calls}}

    def close(self):
        self.closed += 1


class Backend:

    def __init__(self):
        self.gpus = 0

    def status(self, ident):
        return {'status': 'succeeded', 'exit_code': 0}

    def validate_binding(self, step, ident):
        pass

    def active_resources(self):
        return {'gpus': self.gpus, 'cpu_slots': 0}


@pytest.fixture
def loop(tmp_path):
    parent = model(tmp_path / 'parent')
    candidate = model(tmp_path / 'candidate')
    root = tmp_path / 'run'
    Checkpoints(root).initialize(parent)
    atomic_json(root / 'config.json', {'gpus': 2, 'contracts': 'local-interface-contract', 'read_roots': []})
    policy, backend = Policy(), Backend()
    agent = PostTrainLoop(root, policy, backend)
    dev = {
        'status': 'succeeded',
        'model': candidate,
        'evaluation_role': 'independent_dev',
        'scores': {
            'task': {
                'metric': 'accuracy',
                'value': .8,
                'n': 10
            }
        }
    }
    reports = [{
        'status': 'succeeded',
        'mode': 'sft',
        'parent_model': parent,
        'checkpoint': candidate,
        'optimizer_updates': 3
    }, dev, {
        'accepted': True,
        'selected': candidate,
        'parent_model': parent,
        'dev_sha256': digest(dev)
    }]
    steps = []
    for i, (ident, kind) in enumerate([('train', 'sft'), ('dev', 'eval'), ('select', 'select')]):
        path = agent.work / (ident + '.json')
        atomic_json(path, reports[i])
        step = {
            'id': ident,
            'kind': kind,
            'gpus': 2 if i < 2 else 0,
            'cwd': str(agent.work),
            'result_path': str(path),
            'reuse_job_id': ident,
            'artifacts': [{
                'path': str(path)
            }]
        }
        if i: step['depends_on'] = [['train'], ['dev']][i - 1]
        if i == 1: step['evaluation_role'] = 'independent_dev'
        if i == 2: step['decision'] = {'path': str(path), 'field': '/accepted', 'op': 'eq', 'value': True}
        steps.append(step)
    plan = {
        'schema_version': 1,
        'id': 'fixture',
        'run_root': str(root),
        'capacity': {
            'gpus': 2,
            'cpu_slots': 1
        },
        'steps': steps
    }
    folder = root / 'experiments' / digest(plan)
    harness = Harness(folder, plan, backend)
    harness.initialize()
    atomic_json(
        harness.state_path, {
            'plan_sha256': harness.plan_sha,
            'status': 'completed',
            'steps': {
                s['id']: {
                    'status': 'succeeded',
                    'job_id': s['id'],
                    'artifacts': {
                        s['result_path']: file_sha(s['result_path'])
                    }
                }
                for s in steps
            }
        })
    agent.state['experiment'] = str(folder)
    agent.save()
    return agent, parent, candidate


def test_review_and_design_switch_to_selected_weights_after_adoption_and_restart(loop):
    agent, parent, candidate = loop
    agent.tick()
    assert agent.policy.calls == [parent]
    agent.adopt(candidate, 'train', 'dev', 'select')
    agent.tick()
    assert agent.policy.calls[-1] == candidate
    resumed = PostTrainLoop(agent.root, Policy(), agent.backend)
    resumed.tick()
    assert resumed.policy.calls == [candidate]
    assert resumed.state['generation'] == 1 and resumed.state['review'] is None


def test_actions_after_adoption_are_redecided_by_updated_model(loop):
    agent, parent, candidate = loop
    output = agent.work / 'old-model-decision.txt'
    agent.policy.next = [{
        'id': 'adopt',
        'function': {
            'name':
            'adopt_checkpoint',
            'arguments':
            json.dumps({
                'checkpoint': candidate,
                'training_step': 'train',
                'dev_step': 'dev',
                'selection_step': 'select'
            })
        }
    }, {
        'id': 'old-decision',
        'function': {
            'name': 'write_file',
            'arguments': json.dumps({
                'path': str(output),
                'content': 'old'
            })
        }
    }]
    agent.tick()
    assert not output.exists()
    assert 'updated researcher' in agent.history[-1]['content']
    agent.tick()
    assert agent.policy.calls == [parent, candidate]


def test_adoption_rejects_changed_artifacts(loop):
    agent, _, candidate = loop
    atomic_json(agent.work / 'dev.json', {'status': 'succeeded', 'model': candidate})
    with pytest.raises(ValueError, match='changed'):
        agent.adopt(candidate, 'train', 'dev', 'select')


def test_failed_plan_with_live_gpu_worker_does_not_start_research(loop):
    agent, _, _ = loop
    harness = agent.harness()
    state = harness.load()
    state['status'] = 'failed'
    atomic_json(harness.state_path, state)
    agent.backend.gpus = 2
    assert agent.tick() == 'waiting_for_receipt' and not agent.policy.calls


def test_harness_repair_state_returns_to_qwen(loop):
    agent, parent, _ = loop
    harness = agent.harness()
    state = harness.load()
    state['status'] = 'needs_repair'
    atomic_json(harness.state_path, state)
    assert agent.tick() == 'researching'
    assert agent.policy.calls == [parent]


def test_missing_selected_state_rejects_resume(loop):
    agent, _, _ = loop
    agent.checkpoints.path.unlink()
    with pytest.raises(FileNotFoundError):
        PostTrainLoop(agent.root, Policy(), agent.backend)


def test_resume_does_not_replay_an_interrupted_tool_call(loop):
    agent, parent, _ = loop
    path = agent.work / 'must-not-be-replayed.txt'
    agent.history = [{
        'role':
        'assistant',
        'content':
        '',
        'tool_calls': [{
            'id': 'interrupted',
            'function': {
                'name': 'write_file',
                'arguments': json.dumps({
                    'path': str(path),
                    'content': 'replayed'
                })
            }
        }]
    }]
    agent.save()
    restored = PostTrainLoop(agent.root, Policy(), agent.backend)
    restored.tick()
    assert not path.exists()
    assert restored.history[1]['tool_call_id'] == 'interrupted'
    assert 'not replayed' in restored.history[1]['content']
    assert restored.policy.calls == [parent]

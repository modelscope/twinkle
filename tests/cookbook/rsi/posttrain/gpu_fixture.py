"""Opt-in accelerator integration fixture for review, SFT, selection and resume."""
import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

from twinkle.harness.engine import atomic_json, digest, file_sha, read_json


def ref(path):
    return {'path': str(path), 'sha256': file_sha(path)}


def audit(request):
    from twinkle.template import Qwen3_5Template
    parent, work = request['parent'], Path(request['work'])
    train = [json.loads(x) for x in Path(request['train']).read_text().splitlines()]
    dev = [json.loads(x) for x in Path(request['dev']).read_text().splitlines()]
    template = Qwen3_5Template(parent, max_length=256, enable_thinking=False, truncation_strategy='delete')
    encoded = template.batch_encode(train, add_generation_prompt=False)
    if isinstance(encoded, dict):
        encoded = [dict(zip(encoded, values)) for values in zip(*encoded.values())]
    supervised = sum(sum(int(x != -100) for x in row['labels']) for row in encoded)
    manifest = work / 'encoding.json'
    atomic_json(manifest, {'train': {'n_encoded': len(encoded), 'supervised_tokens': supervised}})
    predictions = read_json(work / 'predictions.json')['answers']
    assert len(predictions) == len(dev)
    correct = sum(str(pred).strip() == row['answer'] for pred, row in zip(predictions, dev))
    n = len(dev)
    atomic_json(
        work / 'cases.json', {
            'model': parent,
            'datasets': {
                'arithmetic_fixture': {
                    'n_regressions': 0,
                    'n_improvements': 0,
                    'n_persistent_errors': n - correct,
                    'n_persistent_correct': correct,
                    'n_matched': n,
                    'PARENT': correct / n,
                    'SFT': correct / n
                }
            }
        })
    atomic_json(
        work / 'tokens.json', {
            'method': 'same_template_reencode',
            'encoding_manifest': ref(manifest),
            'sources': [{
                'source': 'arithmetic_fixture',
                'encoded_rows': len(encoded),
                'supervised_tokens': supervised
            }]
        })
    train_prompts = {row['messages'][0]['content'] for row in train}
    dev_prompts = {row['question'] for row in dev}
    atomic_json(
        work / 'splits.json', {
            'passed': not train_prompts.intersection(dev_prompts),
            'scanned_inputs': [ref(request['train']), ref(request['dev'])],
            'train_dev_overlap': len(train_prompts.intersection(dev_prompts)),
            'train_test_overlap': 0,
            'dev_test_overlap': 0
        })
    atomic_json(work / 'audit_result.json', {
        'passed': True,
        'encoded_rows': len(encoded),
        'supervised_tokens': supervised
    })


def evaluate(request):
    import ray

    import twinkle
    from twinkle import DeviceGroup, DeviceMesh
    from twinkle.data_format import SamplingParams
    from twinkle.infra._ray.ray_helper import RayHelper
    from twinkle.sampler import vLLMSampler
    world, tp = request['gpus'], request['tp']
    os.environ['TWINKLE_RAY_NAMESPACE'] = 'posttrain-fixture-eval-' + digest(request)[:16]
    try:
        twinkle.initialize(
            mode='ray',
            nproc_per_node=request['per_node'],
            lazy_collect=False,
            groups=[DeviceGroup(name='fixture_eval', ranks=list(range(world)), device_type='GPU', gpus_per_worker=tp)])
        mesh = DeviceMesh.from_sizes(world_size=world, dp_size=world // tp, tp_size=tp)
        sampler = vLLMSampler(
            model_id=request['candidate'],
            remote_group='fixture_eval',
            device_mesh=mesh,
            engine_args={
                'tensor_parallel_size': tp,
                'dtype': 'bfloat16',
                'gpu_memory_utilization': .95,
                'max_model_len': 1024,
                'max_num_seqs': 4,
                'max_num_batched_tokens': 1024,
                'enforce_eager': True,
                'limit_mm_per_prompt': {
                    'image': 0,
                    'video': 0
                }
            })
        sampler.set_template(
            'Qwen3_5Template',
            model_id=request['candidate'],
            max_length=1024,
            enable_thinking=False,
            truncation_strategy='raise')
        rows = [json.loads(x) for x in Path(request['dev']).read_text().splitlines()]
        responses = sampler.sample([{
            'messages': [{
                'role': 'user',
                'content': row['question']
            }]
        } for row in rows],
                                   sampling_params=SamplingParams(max_tokens=32, temperature=0))
        assert len(responses) == len(rows)
        predictions = [(response.sequences[0].decoded or '').removesuffix('<|im_end|>').strip()
                       for response in responses]
        correct = sum(pred == row['answer'] for pred, row in zip(predictions, rows))
        atomic_json(
            request['dev_result'], {
                'status': 'succeeded',
                'model': request['candidate'],
                'evaluation_role': 'independent_dev',
                'protocol_sha256': digest({
                    'metric': 'exact_match',
                    'data_sha256': file_sha(request['dev'])
                }),
                'scores': {
                    'arithmetic_fixture': {
                        'metric': 'exact_match',
                        'value': correct / len(rows),
                        'n': len(rows)
                    }
                },
                'predictions': predictions
            })
    finally:
        RayHelper.teardown()
        ray.shutdown()


def select(request):
    dev = read_json(request['dev_result'])
    atomic_json(
        request['selection_result'], {
            'accepted': dev['scores']['arithmetic_fixture']['value'] >= .5,
            'selected': request['candidate'],
            'parent_model': request['parent'],
            'dev_sha256': digest(dev)
        })


def model_tool(policy, checkpoint, instruction, name, properties, required):
    schema = {
        'type': 'function',
        'function': {
            'name': name,
            'description': instruction,
            'parameters': {
                'type': 'object',
                'properties': properties,
                'required': required
            }
        }
    }
    messages = [{
        'role': 'system',
        'content': 'Call the supplied function with valid JSON arguments.'
    }, {
        'role': 'user',
        'content': instruction
    }, {
        'role': 'user',
        'content': 'Return one function call.'
    }]
    for _ in range(3):
        result = policy.complete(checkpoint, messages, [schema])
        calls = result['message'].get('tool_calls', [])
        if len(calls) == 1 and calls[0]['function']['name'] == name:
            return json.loads(calls[0]['function']['arguments'])
        messages.append({'role': 'user', 'content': 'Use exactly the supplied function; do not return prose.'})
    raise ValueError('Model did not return the required function call')


def run(root, parent, nodes, per_node):
    from cookbook.rsi.posttrain.backend import AllocationBackend
    from cookbook.rsi.posttrain.checkpoints import Checkpoints
    from cookbook.rsi.posttrain.loop import PostTrainLoop
    from cookbook.rsi.posttrain.policy import TwinklePolicy
    root = Path(root).resolve()
    work = root / 'workspace'
    work.mkdir(parents=True)
    world, tp = nodes * per_node, per_node
    source = Path(__file__).resolve()
    repo = source.parents[4]
    config = {
        'gpus': world,
        'read_roots': [str(repo)],
        'contracts': str(repo / 'cookbook/rsi/posttrain/CONTRACTS.txt'),
        'inference': {
            'gpus_per_node': per_node,
            'tensor_parallel_size': tp,
            'max_model_len': 16384,
            'max_output_tokens': 2048,
            'gpu_memory_utilization': .95,
            'dtype': 'bfloat16',
            'max_num_seqs': 4,
            'max_num_batched_tokens': 4096,
            'enforce_eager': True,
            'limit_mm_per_prompt': {
                'image': 0,
                'video': 0
            },
            'template': 'Qwen3_5Template',
            'template_options': {
                'enable_thinking': False
            }
        }
    }
    Checkpoints(root).initialize(parent)
    atomic_json(root / 'config.json', config)
    train_path, dev_path = work / 'train.jsonl', work / 'dev.jsonl'
    train = [{
        'messages': [{
            'role': 'user',
            'content': f'Compute {i} + 1. Return only the integer.'
        }, {
            'role': 'assistant',
            'content': str(i + 1)
        }]
    } for i in range(world)]
    dev = [{'question': f'Compute {i+100} + 1. Return only the integer.', 'answer': str(i + 101)} for i in range(world)]
    train_path.write_text(''.join(json.dumps(row) + '\n' for row in train))
    dev_path.write_text(''.join(json.dumps(row) + '\n' for row in dev))
    policy = TwinklePolicy(root)
    backend = AllocationBackend(root, world, policy.close)
    agent = PostTrainLoop(root, policy, backend)
    request = {
        'parent': parent,
        'work': str(work),
        'train': str(train_path),
        'dev': str(dev_path),
        'candidate': str(work / 'sft/final'),
        'dev_result': str(work / 'dev_result.json'),
        'selection_result': str(work / 'selection.json'),
        'gpus': world,
        'per_node': per_node,
        'tp': tp
    }
    request_path = work / 'fixture_request.json'
    atomic_json(request_path, request)

    def step(ident, kind, mode, dependencies=(), artifacts=()):
        result = {
            'audit': work / 'audit_result.json',
            'eval': Path(request['dev_result']),
            'select': Path(request['selection_result'])
        }[mode]
        value = {
            'id': ident,
            'kind': kind,
            'gpus': world if kind == 'eval' else 0,
            'cwd': str(work),
            'argv': [sys.executable, str(source), '--mode', mode, '--request',
                     str(request_path)],
            'inputs': [str(source),
                       str(request_path),
                       str(train_path),
                       str(dev_path),
                       str(work / 'predictions.json')],
            'depends_on': list(dependencies),
            'result_path': str(result),
            'artifacts': [{
                'path': str(result)
            }, *[{
                'path': str(work / name)
            } for name in artifacts]]
        }
        if kind == 'eval': value['evaluation_role'] = 'independent_dev'
        if kind == 'select': value['decision'] = {'path': str(result), 'field': '/accepted', 'op': 'eq', 'value': True}
        return value

    def execute_plan(plan):
        path = work / (plan['id'] + '.json')
        atomic_json(path, plan)
        agent.submit(str(path))
        harness = agent.harness()
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            with harness.coordinator_lease(agent.lease):
                state = harness.tick()
            if state['status'] == 'completed': return state
            if state['status'] == 'needs_repair': raise RuntimeError(json.dumps(state))
            time.sleep(2)
        raise TimeoutError('Integration plan exceeded its deadline')

    with (root / '.coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        agent.lease = lock
        resumed = None
        try:
            predictions = model_tool(policy, parent,
                                     'Compute the answers in this order: ' + json.dumps([r['question'] for r in dev]),
                                     'record_predictions', {'answers': {
                                         'type': 'array',
                                         'items': {
                                             'type': 'string'
                                         }
                                     }}, ['answers'])
            atomic_json(work / 'predictions.json', predictions)
            execute_plan({
                'schema_version':
                1,
                'id':
                'fixture-audit',
                'run_root':
                str(root),
                'researcher_checkpoint':
                parent,
                'capacity': {
                    'gpus': world,
                    'cpu_slots': 1
                },
                'steps': [
                    step(
                        'audit',
                        'analysis',
                        'audit',
                        artifacts=('cases.json', 'tokens.json', 'splits.json', 'encoding.json'))
                ]
            })
            summary = model_tool(
                policy, parent,
                'Review these measured case and supervision audits. Propose a one-update SFT integration check: '
                + json.dumps({
                    'cases': read_json(work / 'cases.json'),
                    'tokens': read_json(work / 'tokens.json')
                }), 'record_review', {
                    'findings': {
                        'type': 'array',
                        'items': {
                            'type': 'string'
                        }
                    },
                    'proposed_changes': {
                        'type': 'array',
                        'items': {
                            'type': 'string'
                        }
                    }
                }, ['findings', 'proposed_changes'])
            review = {
                **summary, 'researcher_checkpoint': parent,
                'inputs': [ref(train_path), ref(dev_path)],
                'case_audit': ref(work / 'cases.json'),
                'supervision_audit': ref(work / 'tokens.json'),
                'split_audit': ref(work / 'splits.json')
            }
            atomic_json(work / 'review.json', review)
            agent.execute('complete_review', {'path': str(work / 'review.json')})
            recipe = model_tool(
                policy, parent, 'Choose a conservative positive learning rate and return the SFT integration recipe. '
                f'Use exactly one update, global batch {world}, micro batch 1.', 'record_recipe', {
                    'learning_rate': {
                        'type': 'number'
                    },
                    'steps': {
                        'type': 'integer',
                        'enum': [1]
                    },
                    'batch_size': {
                        'type': 'integer',
                        'enum': [world]
                    },
                    'micro_batch_size': {
                        'type': 'integer',
                        'enum': [1]
                    }
                }, ['learning_rate', 'steps', 'batch_size', 'micro_batch_size'])
            assert recipe['steps'] == 1 and recipe['batch_size'] == world and recipe['micro_batch_size'] == 1
            assert 0 < recipe['learning_rate'] <= 1e-4
            spec = {
                **recipe, 'mode': 'sft',
                'model': parent,
                'data': str(train_path),
                'output': str(work / 'sft'),
                'nodes': nodes,
                'gpus_per_node': per_node,
                'max_length': 256,
                'enable_thinking': False
            }
            spec_path = work / 'sft_spec.json'
            atomic_json(spec_path, spec)
            training = {
                'id': 'train',
                'kind': 'sft',
                'cwd': str(work),
                'gpus': world,
                'argv': [sys.executable, '-m', 'cookbook.rsi.posttrain.sft', '--spec',
                         str(spec_path)],
                'inputs': [str(spec_path), str(train_path),
                           str(repo / 'cookbook/rsi/posttrain/sft.py')],
                'result_path': str(work / 'sft/result.json'),
                'artifacts': [{
                    'path': str(work / 'sft/result.json')
                }],
                'progress': {
                    'path': str(work / 'sft/progress.json'),
                    'field': '/optimizer_updates',
                    'stale_seconds': 600
                }
            }
            execute_plan({
                'schema_version':
                1,
                'id':
                'fixture-sft-dev-select',
                'run_root':
                str(root),
                'researcher_checkpoint':
                parent,
                'training_parent':
                parent,
                'capacity': {
                    'gpus': world,
                    'cpu_slots': 1
                },
                'steps':
                [training,
                 step('dev', 'eval', 'eval', ('train', )),
                 step('select', 'select', 'select', ('dev', ))]
            })
            adoption = agent.adopt(request['candidate'], 'train', 'dev', 'select')
            request_file = work / 'next_round.txt'
            request_file.write_text('Inspect experiment_status once using the adopted checkpoint.')
            config['request_file'] = str(request_file)
            atomic_json(root / 'config.json', config)
            next_policy = TwinklePolicy(root)
            resumed = PostTrainLoop(root, next_policy, AllocationBackend(root, world, next_policy.close))
            resumed.lease = lock
            resumed.tick()
            assert resumed.checkpoints.load()['checkpoint'] == request['candidate']
            response_paths = sorted((root / 'policy').glob('response_*.json'), key=lambda p: p.stat().st_mtime_ns)
            response = read_json(response_paths[-1])
            assert response['checkpoint'] == request['candidate']
            proof = {
                'status': 'succeeded',
                'training': read_json(work / 'sft/result.json'),
                'metrics': read_json(work / 'sft/progress.json'),
                'dev': read_json(request['dev_result']),
                'adoption': adoption,
                'resumed_researcher': response['checkpoint'],
                'gpus': world
            }
            atomic_json(root / 'gpu_validation.json', proof)
            resumed.policy.close()
            return proof
        finally:
            if resumed is not None:
                resumed.policy.close()
            policy.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('audit', 'eval', 'select'))
    parser.add_argument('--request', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--per-node', type=int, default=8)
    args = parser.parse_args()
    if args.mode:
        {'audit': audit, 'eval': evaluate, 'select': select}[args.mode](read_json(args.request))
    else:
        print(json.dumps(run(args.root, args.model, args.nodes, args.per_node)))

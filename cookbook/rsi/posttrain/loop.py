# Copyright (c) ModelScope Contributors. All rights reserved.
"""The selected Qwen reviews evidence, writes recipes, and continues after adoption."""
import fcntl
import json
import time
from pathlib import Path

from twinkle.harness.engine import Harness, atomic_json, digest, file_sha, read_json, validate_plan
from .checkpoints import Checkpoints
from .review import checked, validate_review


def function(name, description, properties, required):
    return {
        'type': 'function',
        'function': {
            'name': name,
            'description': description,
            'parameters': {
                'type': 'object',
                'properties': properties,
                'required': required
            }
        }
    }


STRING = {'type': 'string'}
TERMINAL = {'completed', 'needs_repair', 'failed', 'blocked'}
TOOLS = [
    function('read_file', 'Read a local artifact or source file. Start with the review and plan contracts.', {
        'path': STRING,
        'offset': {
            'type': 'integer'
        }
    }, ['path']),
    function('write_file', 'Write a script, review, or experiment plan in the run workspace.', {
        'path': STRING,
        'content': STRING
    }, ['path', 'content']),
    function(
        'submit_experiment_plan', 'Freeze and execute a harness DAG. CPU audits precede review; '
        'SFT requires a completed evidence-bound review. GPU tasks release the research engine.', {'path': STRING},
        ['path']),
    function('experiment_status', 'Read actual process receipts and verified artifacts.', {}, []),
    function('complete_review', 'Bind executed case, supervision, and split audits to a Qwen-authored review.',
             {'path': STRING}, ['path']),
    function(
        'adopt_checkpoint', 'Adopt a trained checkpoint selected by measured independent dev. '
        'All subsequent review, design and training use it, including after restart.', {
            'checkpoint': STRING,
            'training_step': STRING,
            'dev_step': STRING,
            'selection_step': STRING
        }, ['checkpoint', 'training_step', 'dev_step', 'selection_step']),
]


class PostTrainLoop:

    def __init__(self, root, policy, backend):
        self.root = Path(root).resolve()
        self.config = read_json(self.root / 'config.json')
        self.work = self.root / 'workspace'
        self.work.mkdir(exist_ok=True)
        self.policy, self.backend = policy, backend
        self.checkpoints = Checkpoints(self.root)
        self.checkpoints.load()
        self.state_path = self.root / 'state.json'
        self.state = read_json(self.state_path) if self.state_path.exists() else {
            'phase': 'review',
            'generation': 0,
            'review': None,
            'experiment': None
        }
        self.history_path = self.root / 'private_history.json'
        self.history = read_json(self.history_path) if self.history_path.exists() else []
        self.lease = None

    def save(self):
        atomic_json(self.state_path, self.state)
        atomic_json(self.history_path, self.history)

    def event(self, kind, **fields):
        with (self.root / 'events.jsonl').open('a') as log:
            log.write(json.dumps({'at': time.time(), 'kind': kind, **fields}) + '\n')

    def path(self, value, write=False):
        path = Path(value).resolve()
        roots = [self.work] if write else [self.work, *map(Path, self.config.get('read_roots', []))]
        if not Path(value).is_absolute() or not any(path.is_relative_to(p.resolve()) for p in roots):
            raise ValueError('Path is outside the configured artifact roots')
        return path

    def harness(self):
        if not self.state.get('experiment'):
            return None
        folder = Path(self.state['experiment'])
        return Harness(folder, read_json(folder / 'plan.json'), self.backend)

    def status(self):
        harness = self.harness()
        return harness.load() if harness else {'status': 'no_experiment'}

    def completed_artifacts(self):
        artifacts = {}
        for path in (self.root / 'experiments').glob('*/state.json'):
            for step in read_json(path)['steps'].values():
                if step['status'] == 'succeeded' and self.backend.status(step['job_id']).get('exit_code') == 0:
                    for name, sha in step['artifacts'].items():
                        if file_sha(name) != sha:
                            raise ValueError('Completed audit changed')
                        artifacts[name] = sha
        return artifacts

    def submit(self, path):
        previous = self.harness()
        if previous and previous.load().get('status') not in TERMINAL:
            raise ValueError('Finish the current experiment before submitting a repair')
        plan = read_json(self.path(path))
        active = self.checkpoints.load()['checkpoint']
        if plan.get('researcher_checkpoint') != active or plan['run_root'] != str(self.root):
            raise ValueError('Plan must identify its current researcher and run')
        if plan['capacity']['gpus'] != self.config['gpus']:
            raise ValueError('Plan capacity differs from this allocation')
        training = [s for s in plan['steps'] if s['kind'] == 'sft']
        if training:
            if plan.get('training_parent') != active or not self.state.get('review'):
                raise ValueError('Review the selected parent before SFT')
            ref = self.state['review']
            checked(ref)
            validate_review(ref['path'], active, self.completed_artifacts())
        for step in plan['steps']:
            self.path(step['cwd'], write=True)
            self.path(step['result_path'], write=True)
            if step.get('reuse_job_id'):
                continue
            argv = step['argv']
            if step['kind'] == 'sft':
                if '--spec' not in argv:
                    raise ValueError('Training needs an explicit --spec')
                spec_path = self.path(argv[argv.index('--spec') + 1])
                spec = read_json(spec_path)
                if spec.get('model') != active or spec.get('mode') != 'sft':
                    raise ValueError('Train the selected Qwen checkpoint; this entry enables SFT')
                if 'nodes' in spec and 'gpus_per_node' in spec and (spec['nodes'] * spec['gpus_per_node']
                                                                    != step['gpus']):
                    raise ValueError('Recipe topology differs from the declared training allocation')
                review = read_json(self.state['review']['path'])
                bound_inputs = {str(checked(ref)) for ref in review['inputs']}
                if spec.get('data'):
                    if str(Path(spec['data']).resolve()) not in bound_inputs:
                        raise ValueError('Training data was not bound by the completed review')
                elif spec.get('cache_manifest'):
                    audit = read_json(checked(review['supervision_audit']))
                    if Path(spec['cache_manifest']).resolve() != checked(audit['encoding_manifest']).resolve():
                        raise ValueError('Encoded training data differs from the reviewed manifest')
                else:
                    raise ValueError('Bind data or cache_manifest in the SFT spec')
                if str(spec_path) not in [x if isinstance(x, str) else x['path'] for x in step['inputs']]:
                    raise ValueError('Bind the training spec in frozen inputs')
            step['inputs'] = [{
                'path': str(self.path(x)),
                'sha256': file_sha(self.path(x))
            } if isinstance(x, str) else x for x in step['inputs']]
        validate_plan(plan)
        folder = self.root / 'experiments' / digest(plan)
        harness = Harness(folder, plan, self.backend)
        harness.initialize()
        self.state.update(experiment=str(folder), phase='executing')
        self.save()
        self.event('plan_submitted', checkpoint=active, step_count=len(plan['steps']))
        return {'experiment': str(folder), 'plan_sha256': harness.plan_sha}

    def adopt(self, checkpoint, training_step, dev_step, selection_step):
        harness = self.harness()
        if not harness:
            raise ValueError('No experiment receipts')
        state = harness.load()
        steps = {s['id']: s for s in harness.plan['steps']}
        requested = [(training_step, 'sft'), (dev_step, 'eval'), (selection_step, 'select')]
        reports, evidence = [], {}
        for ident, kind in requested:
            step, entry = steps[ident], state['steps'][ident]
            if step['kind'] != kind or entry['status'] != 'succeeded':
                raise ValueError('Adoption requires successful training, dev and selection steps')
            harness.backend.validate_binding(step, entry['job_id'])
            receipt = self.backend.status(entry['job_id'])
            if receipt.get('status') != 'succeeded' or receipt.get('exit_code') != 0:
                raise ValueError('Adoption process receipt is not successful')
            from twinkle.harness.engine import validate_artifacts
            if validate_artifacts(step) != entry['artifacts']:
                raise ValueError('Adoption artifacts changed')
            reports.append(read_json(step['result_path']))
            evidence[ident] = {
                'job_id': entry['job_id'],
                'path': step['result_path'],
                'sha256': file_sha(step['result_path'])
            }
        if steps[dev_step].get('evaluation_role') != 'independent_dev':
            raise ValueError('Select with independent dev')
        self.policy.close()
        parent = self.checkpoints.load()['checkpoint']
        active = self.checkpoints.adopt(checkpoint, parent, *reports, evidence)
        self.state.update(phase='review', generation=active['generation'], review=None)
        self.save()
        self.event('checkpoint_adopted', generation=active['generation'], checkpoint=active['checkpoint'])
        return {'researcher_checkpoint': active['checkpoint'], 'training_parent': active['checkpoint']}

    def execute(self, name, args):
        if name == 'read_file':
            lines = self.path(args['path']).read_text().splitlines()
            offset = args.get('offset', 0)
            return {'content': '\n'.join(lines[offset:offset + 200])[:24000], 'total_lines': len(lines)}
        if name == 'write_file':
            path = self.path(args['path'], write=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            if self.harness() and self.harness().load().get('status') not in TERMINAL:
                raise ValueError('Preserve active experiment inputs; wait for its receipt')
            path.write_text(args['content'])
            return {'path': str(path), 'sha256': file_sha(path)}
        if name == 'submit_experiment_plan':
            return self.submit(**args)
        if name == 'experiment_status':
            return self.status()
        if name == 'complete_review':
            path = self.path(args['path'])
            self.state['review'] = validate_review(path,
                                                   self.checkpoints.load()['checkpoint'], self.completed_artifacts())
            self.state['phase'] = 'design'
            self.save()
            return self.state['review']
        if name == 'adopt_checkpoint':
            return self.adopt(**args)
        raise ValueError('Unknown tool: ' + name)

    def tick(self):
        harness = self.harness()
        if harness and harness.load().get('status') not in TERMINAL:
            with harness.coordinator_lease(self.lease):
                state = harness.tick()
            observed = self.state.setdefault('observed_steps', {})
            for step in harness.plan['steps']:
                entry = state['steps'][step['id']]
                key = harness.plan_sha + ':' + step['id']
                signature = [entry['status'], entry.get('progress_value')]
                if observed.get(key) != signature:
                    if entry['status'] in ('succeeded', 'failed', 'blocked'):
                        self.event(
                            'task_completed',
                            job_id=entry.get('job_id'),
                            status=entry['status'],
                            task_kind=step['kind'])
                    elif entry['status'] == 'running':
                        self.event('process_started', job_id=entry.get('job_id'), task_kind=step['kind'])
                    if step['kind'] == 'sft' and step.get(
                            'progress', {}).get('field') in ('/optimizer_updates', '/optimizer_update',
                                                             '/step') and 'progress_value' in entry:
                        self.event('training_step', optimizer_updates=entry['progress_value'])
                    observed[key] = signature
            self.save()
            if state['status'] not in TERMINAL:
                return 'waiting_for_receipt'
        resources = self.backend.active_resources()
        if resources.get('uncertain') or resources.get('gpus', 0):
            return 'waiting_for_receipt'
        active = self.checkpoints.load()
        if active['generation'] != self.state['generation']:
            self.state.update(generation=active['generation'], phase='review', review=None)
        # A crash can happen after dispatch/adoption but before saving the tool reply.
        # Receipts and checkpoint state are authoritative; do not replay those actions.
        pending = {}
        for message in self.history:
            if message['role'] == 'assistant':
                pending = {call['id']: call for call in message.get('tool_calls', [])}
            elif message['role'] == 'tool':
                pending.pop(message['tool_call_id'], None)
        for ident in pending:
            self.history.append({
                'role':
                'tool',
                'tool_call_id':
                ident,
                'content':
                json.dumps({
                    'interrupted':
                    'Controller resumed; inspect actual experiment/selection state. Action was not replayed.'
                })
            })
        if pending:
            self.save()
        request = Path(self.config['request_file']).read_text() if self.config.get('request_file') else ''
        messages = [{
            'role':
            'system',
            'content':
            'You are the selected Qwen researcher. Review actual paired errors and encoded supervision, '
            'design small post-training experiments, and inspect real receipts. Independent dev selects '
            'checkpoints; final test reports acceptance. Keep test examples out of training. '
            'Read the local contracts before writing review/plan JSON. After adoption all decisions use '
            'the selected trained checkpoint. Use tools to execute, inspect failures and repair.'
        }, {
            'role': 'user',
            'content': request
        }, *self.history, {
            'role':
            'user',
            'content':
            json.dumps({
                'checkpoint': active['checkpoint'],
                'generation': active['generation'],
                'workspace': str(self.work),
                'state': self.state,
                'experiment': self.status(),
                'contracts': self.config['contracts']
            })
        }]
        response = self.policy.complete(active['checkpoint'], messages, TOOLS)
        if response['checkpoint'] != active['checkpoint']:
            raise ValueError('Research inference used a different checkpoint')
        message = response['message']
        self.history.append(message)
        self.save()
        self.event(
            'research_turn',
            generation=active['generation'],
            checkpoint=active['checkpoint'],
            usage=response.get('usage', {}))
        generation = active['generation']
        for call in message.get('tool_calls', []):
            try:
                if self.checkpoints.load()['generation'] != generation:
                    result = {'deferred': 'Checkpoint adopted; the updated researcher must decide the next action'}
                else:
                    result = self.execute(call['function']['name'], json.loads(call['function']['arguments']))
            except Exception as exc:
                result = {'error': f'{type(exc).__name__}: {exc}'}
            self.history.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result)})
            self.save()
        return 'researching'

    def run(self, max_turns=None):
        with (self.root / '.coordinator.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.lease = lock
            try:
                turns = 0
                while not (self.root / 'STOP_REQUESTED').exists() and (max_turns is None or turns < max_turns):
                    status = self.tick()
                    turns += status == 'researching'
                    if status == 'waiting_for_receipt':
                        time.sleep(2)
            finally:
                self.policy.close()
                self.lease = None

# Copyright (c) ModelScope Contributors. All rights reserved.
"""Twinkle vLLM inference in a releasable, checkpoint-specific subprocess."""
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

from twinkle.harness.engine import atomic_json, read_json
from twinkle.harness.local import process_identity


def fit_messages(messages, tools, template, budget):
    """Fit native token counts, dropping only whole historical tool exchanges."""
    prefix, history, suffix = messages[:2], messages[2:-1], messages[-1:]

    def fits(start):
        result = prefix + history[start:] + suffix
        try:
            tokens = len(template.encode({'messages': result, 'tools': tools}, add_generation_prompt=True)['input_ids'])
        except ValueError as exc:
            if 'length' not in str(exc).lower():
                raise
            return result, False
        return result, tokens <= budget

    result, okay = fits(0)
    if okay:
        return result
    boundaries = [i for i, message in enumerate(history) if i and message['role'] != 'tool'] + [len(history)]
    result, okay = fits(len(history))
    if not okay:
        raise ValueError('Current objective and state exceed the native context budget')
    low, high = 0, len(boundaries) - 1
    while low <= high:
        middle = (low + high) // 2
        candidate, okay = fits(boundaries[middle])
        if okay:
            result = candidate
            high = middle - 1
        else:
            low = middle + 1
    return result


class AttachedProcess:
    """Recover only the exact engine process recorded by this run."""

    def __init__(self, saved, root):
        if saved['host'] != socket.gethostname():
            raise RuntimeError('Resume the researcher on its original allocation head')
        self.saved, self.root, self.pid = saved, str(root), saved['pid']
        self.returncode = None

    def poll(self):
        try:
            identity = process_identity(self.pid)
            cmd = Path('/proc', str(self.pid), 'cmdline').read_bytes()
            if (identity['state'] == 'Z' or identity['start_ticks'] != self.saved['start_ticks']
                    or b'cookbook.rsi.posttrain.policy' not in cmd or self.root.encode() not in cmd):
                raise ProcessLookupError('Recorded engine identity changed')
        except OSError:
            self.returncode = 0 if (Path(self.root) / 'policy/stopped.json').exists() else 1
        return self.returncode

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while self.poll() is None:
            if time.monotonic() > deadline:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(.2)
        return self.returncode


def parse_response(decoded, stop_reason):
    from twinkle.template.tools.qwen import HermesQwenParser
    if str(stop_reason) == 'length':
        raise ValueError('Research response exceeded its output budget')
    parser = HermesQwenParser()
    text = decoded.split('</think>', 1)[-1].removesuffix('<|im_end|>').strip()
    calls = []
    if '<tool_call>' in text and '</tool_call>' in text:
        for call in parser.parse(text):
            fn = call['function']
            calls.append({
                'id': 'call_' + uuid.uuid4().hex,
                'type': 'function',
                'function': {
                    'name': fn['name'],
                    'arguments': json.dumps(fn['arguments'])
                }
            })
    return {'role': 'assistant', 'content': parser.clean(text).strip(), 'tool_calls': calls}


class TwinklePolicy:

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.process = None
        self.checkpoint = None
        saved_path = self.root / 'policy/process.json'
        if saved_path.exists():
            saved = read_json(saved_path)
            attached = AttachedProcess(saved, self.root)
            if attached.poll() is None:
                self.process, self.checkpoint = attached, saved['checkpoint']

    def close(self):
        if self.process is None:
            return
        atomic_json(self.root / 'policy/stop.json', {'at': time.time()})
        try:
            self.process.wait(timeout=180)
        except subprocess.TimeoutExpired as exc:
            # Do not reserve training GPUs while inference ownership is unresolved.
            raise RuntimeError('Research engine has not released its allocation') from exc
        if self.process.returncode:
            raise RuntimeError('Research engine teardown failed; inspect the actual worker log')
        self.process = self.checkpoint = None

    def complete(self, checkpoint, messages, tools):
        folder = self.root / 'policy'
        folder.mkdir(exist_ok=True)
        if self.process is not None and (self.checkpoint != checkpoint or self.process.poll() is not None):
            self.close()
        if self.process is None:
            for name in ('stop.json', 'ready.json', 'stopped.json'):
                (folder / name).unlink(missing_ok=True)
            # Abandon incomplete old requests instead of replaying tool turns.
            for pending in folder.glob('request_*.json'):
                reply = pending.with_name(pending.name.replace('request_', 'response_'))
                if not reply.exists():
                    atomic_json(reply, {'status': 'failed', 'error': 'Previous inference session interrupted'})
            with (folder / 'worker.log').open('ab') as log:
                env = dict(os.environ)
                repo = Path(__file__).resolve().parents[3]
                env['PYTHONPATH'] = os.pathsep.join([str(repo / 'src'), str(repo), env.get('PYTHONPATH', '')])
                self.process = subprocess.Popen([
                    sys.executable, '-m', 'cookbook.rsi.posttrain.policy', '--root',
                    str(self.root), '--checkpoint', checkpoint
                ],
                                                stdout=log,
                                                stderr=subprocess.STDOUT,
                                                env=env,
                                                start_new_session=True)
            self.checkpoint = checkpoint
            atomic_json(
                folder / 'process.json', {
                    'pid': self.process.pid,
                    'host': socket.gethostname(),
                    'start_ticks': process_identity(self.process.pid)['start_ticks'],
                    'checkpoint': checkpoint
                })
            deadline = time.monotonic() + 2400
            while not (folder / 'ready.json').exists():
                self.check_alive(deadline)
                time.sleep(1)
            if read_json(folder / 'ready.json')['checkpoint'] != checkpoint:
                raise RuntimeError('Research engine loaded the wrong checkpoint')
        ident = uuid.uuid4().hex
        request = folder / ('request_' + ident + '.json')
        response = folder / ('response_' + ident + '.json')
        atomic_json(request, {'messages': messages, 'tools': tools})
        deadline = time.monotonic() + 1800
        while not response.exists():
            self.check_alive(deadline)
            time.sleep(.2)
        result = read_json(response)
        if result.get('status') != 'succeeded':
            raise RuntimeError(result.get('error', 'Research inference failed'))
        return result

    def check_alive(self, deadline):
        if self.process.poll() is not None:
            raise RuntimeError('Research engine exited; inspect its worker log')
        if time.monotonic() > deadline:
            raise TimeoutError('Research engine timed out')


def serve(root, checkpoint):
    import os
    import ray

    import twinkle
    from twinkle import DeviceGroup, DeviceMesh
    from twinkle.data_format import SamplingParams
    from twinkle.infra._ray.ray_helper import RayHelper
    from twinkle.sampler import vLLMSampler
    from twinkle.template import Qwen3_5Template
    config = read_json(root / 'config.json')['inference']
    tp = int(config['tensor_parallel_size'])
    context = int(config['max_model_len'])
    os.environ['TWINKLE_RAY_NAMESPACE'] = 'posttrain-policy-' + root.name
    folder = root / 'policy'
    try:
        twinkle.initialize(
            mode='ray',
            nproc_per_node=int(config['gpus_per_node']),
            lazy_collect=False,
            groups=[DeviceGroup(name='researcher', ranks=list(range(tp)), device_type='GPU', gpus_per_worker=tp)])
        mesh = DeviceMesh.from_sizes(world_size=tp, dp_size=1, tp_size=tp)
        engine = {
            k: v
            for k, v in config.items()
            if k not in ('gpus_per_node', 'template', 'template_options', 'max_output_tokens')
        }
        sampler = vLLMSampler(model_id=checkpoint, remote_group='researcher', device_mesh=mesh, engine_args=engine)
        template_options = {'enable_thinking': True, **config.get('template_options', {})}
        sampler.set_template(
            config['template'],
            model_id=checkpoint,
            max_length=context,
            truncation_strategy='raise',
            **template_options)
        counter = Qwen3_5Template(checkpoint, max_length=context, truncation_strategy='raise', **template_options)
        atomic_json(folder / 'ready.json', {'checkpoint': checkpoint, 'at': time.time()})
        while not (folder / 'stop.json').exists():
            pending = [
                p for p in sorted(folder.glob('request_*.json'))
                if not p.with_name(p.name.replace('request_', 'response_')).exists()
            ]
            for path in pending:
                request = read_json(path)
                started = time.monotonic()
                try:
                    request['messages'] = fit_messages(request['messages'], request['tools'], counter,
                                                       context - int(config.get('max_output_tokens', 16384)))
                    response = sampler.sample([request],
                                              sampling_params=SamplingParams(
                                                  max_tokens=int(config.get('max_output_tokens', 16384)),
                                                  temperature=.6,
                                                  top_p=.95,
                                                  top_k=20,
                                                  stop=['<|im_end|>'],
                                                  include_stop_str_in_output=True))[0]
                    seq = response.sequences[0]
                    result = {
                        'status': 'succeeded',
                        'checkpoint': checkpoint,
                        'message': parse_response(seq.decoded or '', seq.stop_reason),
                        'usage': {
                            'input_tokens': len(response.prompt_token_ids or []),
                            'output_tokens': len(seq.tokens or []),
                            'seconds': time.monotonic() - started
                        }
                    }
                except Exception as exc:
                    result = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
                atomic_json(path.with_name(path.name.replace('request_', 'response_')), result)
            time.sleep(.2)
    finally:
        RayHelper.teardown()
        ray.shutdown()
        atomic_json(folder / 'stopped.json', {'checkpoint': checkpoint, 'at': time.time()})


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    serve(args.root, args.checkpoint)

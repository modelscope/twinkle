import json

from cookbook.rsi.posttrain.trace import export_trace


def test_export_uses_typed_allowlist_and_excludes_prompts_paths_and_tool_arguments(tmp_path):
    secret = 'PRIVATE_USER_PROMPT_DO_NOT_PUBLISH'
    path = tmp_path / 'events.jsonl'
    records = [
        {
            'kind': 'researcher',
            'text': secret
        },
        {
            'kind': 'model_usage',
            'model': '/private/owner/checkpoint',
            'text': secret,
            'usage': {
                'input_tokens': 100,
                'output_tokens': 20,
                'seconds': 1.5,
                'prompt': secret
            }
        },
        {
            'kind': 'task_completed',
            'status': 'succeeded',
            'prompt': secret,
            'argv': [secret]
        },
        {
            'kind': 'training_step',
            'optimizer_updates': secret,
            'generation': secret,
            'status': secret
        },
        {
            'kind': 'research_turn',
            'checkpoint': secret,
            'usage': {
                'seconds': float('inf')
            }
        },
    ]
    path.write_text('\n'.join(json.dumps(x) for x in records) + '\n{partial')
    output = tmp_path / 'trace.json'
    assert export_trace(path, output) == 4
    text = output.read_text()
    assert secret not in text and '/private/' not in text and 'prompt' not in text and 'argv' not in text
    value = json.loads(text)
    assert value['events'][0]['input_tokens'] == 100
    assert value['events'][0]['checkpoint'] == 'checkpoint_0'
    assert value['events'][1]['status'] == 'succeeded'
    assert value['events'][2] == {'event': 'training_step'}

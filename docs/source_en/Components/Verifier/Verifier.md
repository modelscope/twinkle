
# Verifier

`twinkle_agentic.verifier` gives a task two kinds of scores:

- `result_check`: after the episode ends, run an ordinary program against the state left behind (files written, command exit codes, the last answer), without a judge model. The same trajectory always gets the same reward, so filtering by difficulty is stable.
- `rubric_score`: scores the task itself (three dimensions: novelty, usefulness, complexity). A judge model answers PASS / FAIL item by item against fixed criteria, and the numbers are computed locally. It is used by the challenger to filter auto-generated tasks and does not enter the reward.

## Result check (result_check)

### Check

```python
from twinkle_agentic.verifier import Check

checks = [
    Check('file_exists', path='report.csv'),
    Check('file_contains', path='report.csv', value='total', weight=2.0),
    Check('shell', code='python -m json.tool config.json', timeout=30),
    Check('answer_number', value=3.14, abs_tol=1e-2, unit='cm'),
]
```

Construction validates `kind`, `weight > 0`, and the fields required by that kind; errors are raised at the task definition rather than surfacing only during training.

| Field | Meaning |
|---|---|
| `kind` | Check type, see the table below |
| `path` | Workspace-relative path read by `file_*` and `lean` |
| `value` | Expected substring / exact text / JSON value / number, interpreted by kind |
| `pattern` | Regex; `file_contains` and the output of `shell`/`python` can use it for matching instead |
| `code` | Command for `shell` or source code for `python` |
| `key` | Dotted path for `file_json`, e.g. `a.b.0.c`; integer segments index lists |
| `expect_exit` | Required exit code for `shell` / `python`. Default 0 |
| `weight` | Score weight. Default 1.0 |
| `timeout` | Time limit in seconds for kinds that run a program. Default is the `RESULT_CHECK_TIMEOUT` environment variable (60) |
| `description` | Description shown in the report |
| `abs_tol` / `rel_tol` / `unit` | Tolerance and unit suffix for `answer_number` |
| `query` / `db_path` / `expect_rows` / `ordered` | Query, SQLite file, expected rows, and whether to compare in order for `sql_query` |
| `min_published` | Earliest publish date required by `web_receipt` |
| `theorem` / `lean_project` | Name of the declaration that `lean` requires to exist, and the lake project directory |

Check types:

| kind | Reads | Verdict |
|---|---|---|
| `file_exists` / `file_absent` | `path` | Whether the file exists |
| `file_contains` | `path` text | Contains the `value` substring, or matches `pattern` (`re.S`) |
| `file_equals` | `path` text | Equals `value` after `strip()` |
| `file_json` | `path` JSON | The value at `key` equals `value` (both sides `strip()`ed for strings) |
| `shell` / `python` | Runs `code` inside the episode environment | Exit code equals `expect_exit`; then the output is checked against `pattern` or `value` |
| `hidden_python` | Same as `python` | Same verdict as `python`; the kind name distinguishes checks in a task declaration that the agent is not supposed to see |
| `answer_contains` / `answer_equals` / `answer_one_of` / `answer_regex` | Last assistant message | Contains substring / equals / is in the `value` list / matches `pattern` |
| `answer_number` | Last assistant message | A single number after removing the `unit` suffix; `isclose(value, rel_tol, abs_tol)` |
| `sql_query` | `db_path` SQLite | Executes `query` over a read-only connection and compares the result rows with `expect_rows`; unordered by default |
| `web_receipt` | `ctx.receipts` | Every URL in `value` appears in the records the search tool actually returned or fetched; when `min_published` is set, a publish date no earlier than it is also required |
| `lean` | Compiles `path` in the environment | `lake env lean` passes, the output contains no `sorry`, and the file has a declaration named `theorem` |

### CheckContext and where checks run

```python
from twinkle_agentic.verifier import CheckContext, run_checks

report = run_checks(checks, CheckContext(workspace, final_answer, env, episode_id, receipts))
```

- `workspace`: the directory the episode wrote to. Paths of `file_*` and `sql_query` must resolve inside this directory; going outside is recorded as a failure.
- `final_answer`: the text of the last assistant message, read by `answer_*`.
- `env` / `episode_id`: `shell` / `python` / `lean` run inside `env.run_script(episode_id, code, interpreter, timeout)` and see the state the agent left behind. With `env=None`, it falls back to `LocalEnv`'s executor on `workspace`, which is only correct when the episode itself also ran locally; `lean` is recorded as a failure without an env. Without an env, a single check has a 2 GB memory limit.
- `receipts`: records the search tool returned within this episode, each containing `urls: [{url, published}]`, used by `web_receipt`.

### CheckReport

```python
report = run_checks(checks, ctx, mode='fraction')   # or 'all_or_nothing'
report.score          # reward
report.n_passed, report.n_total
report.all_passed     # n_total > 0 and all passed
report.failures()     # ['<description>: <detail>', ...]
report.to_dict()
```

- `mode='fraction'`: the weight of passed items divided by the total weight, giving partial credit. `all_or_nothing`: 1.0 if all pass, otherwise 0.0.
- An empty check list scores 0.0: a task whose checks were forgotten does not show up as solved.
- An exception raised by a single check is recorded as a failure of that item and does not interrupt scoring of the whole batch.

`checks_from_dicts(list_of_dicts)` turns the dicts in a task file into `Check`s.

### In a rollout

`MultiTurnRollout` no longer runs checks itself: the `checks` column of a task row is packed into the trajectory's `user_data` with the data, and the `on_episode_end` hook reads it and calls `run_checks` on its own when the episode ends, before the env session is closed. The hook returns `{'scores': [...], 'evidence': {...}}`; the scores are weighted by `episode_end_weights` and folded into `rewards.env`, and the evidence is persisted as the trajectory's `episode_end` column. If the hook raises or returns a malformed shape, the trajectory's env reward becomes None with a warning.

```python
from twinkle.data_format import ground_truth, last_assistant_text
from twinkle_agentic.verifier import CheckContext, checks_from_dicts, run_checks


def score_checks(traj, env, episode_id):
    report = run_checks(
        checks_from_dicts(ground_truth(traj, 'checks') or []),
        CheckContext(
            workspace=env.workspace(episode_id), final_answer=last_assistant_text(traj),
            env=env, episode_id=episode_id))
    return {'scores': [report.score], 'evidence': {'check_report': report.to_dict()}}


rollout = MultiTurnRollout(..., on_episode_end=score_checks)
```

## Task scoring (rubric_score)

```python
from twinkle_agentic.verifier import score_task, score_tasks

result = score_task(statement, check, references)   # RubricResult
result.scores      # {'novelty': 0.67, 'usefulness': 1.0, 'complexity': 0.5}; dimensions not evaluated are None
result.verdicts    # final verdict per criterion
result.pass_rates  # pass ratio per criterion
result.ok          # no errors and at least one dimension has a score
result.error

results = score_tasks([{'statement': ..., 'check': ..., 'references': [...]}, ...], workers=8)
```

### Scoring method

- The built-in `CRITERIA` has 9 `Criterion(dimension, text, is_hard, needs_references)` items, belonging to `novelty` / `usefulness` / `complexity`. Each is worded as "PASS is good"; items with `is_hard` have weight 3, the rest weight 1.
- A dimension's score is the weighted pass ratio of that dimension's verdicts, in `[0, 1]`. The three items with `needs_references=True` take part only when `references` is passed; without a reference set `novelty` is `None` and is excluded from the average automatically, rather than being dragged down as 0.
- The judge only outputs `<index>: PASS|FAIL` lines; `parse_verdicts` reads by index rather than by position, and a missing line is recorded as `None`; forms such as `'1) yes'` and `'1. FAIL'` are both readable.
- One vote by default (`MAX_VOTES=1`). After raising `max_votes`, extra votes are cast only when a dimension falls within the middle `margin=0.25` band, and the extra votes use temperature 1.0.
- `max_tokens=256` only limits the visible output; the thinking length of reasoning models is controlled by `extra_body`, e.g. `{'thinking_budget': 512}`, otherwise `LLM_BACKUP_TIMEOUT` (120 s by default) may truncate it.

### Judge configuration

When `score_task` is called without `client`, it builds an `OpenAI` client from the `LLM_BACKUP_MODEL` (or `RUBRIC_MODEL`), `LLM_BACKUP_API_KEY`, `LLM_BACKUP_BASE_URL`, `LLM_BACKUP_TIMEOUT`, and `LLM_BACKUP_MAX_RETRIES` environment variables, with default model `qwen3.8-max`. The `client` argument accepts any object callable as `api({'messages': ...}, sampling_params)`, for testing.

`build_rubric_prompt(statement, check, references, criteria, reference_chars=600)` returns the messages sent to the judge, with each reference task truncated to `reference_chars`. Pass `criteria=` for custom criteria; the `dimension` value decides which dimension an item aggregates into.

`score_task` does not raise: an API failure is written into `error` and the scores are empty.

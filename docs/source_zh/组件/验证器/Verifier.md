
# Verifier

`twinkle_agentic.verifier` 给一个任务打两类分：

- `result_check`：episode 结束后对留下的状态（写出的文件、命令退出码、最后一轮回答）跑普通程序判定，不经 judge 模型。同一轨迹永远得到同一奖励，按难度过滤才稳定。
- `rubric_score`：对任务本身打分（新颖、有用、复杂三个维度），由 judge 模型对固定标准逐条回答 PASS / FAIL，数值在本地算。供 challenger 筛选自动生成的任务，不进入奖励。

## 结果检查（result_check）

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

构造时校验 `kind`、`weight > 0` 及该 kind 必需的字段，错误在任务定义处抛出，而不是训练中才暴露。

| 字段 | 含义 |
|---|---|
| `kind` | 检查类型，见下表 |
| `path` | `file_*` 与 `lean` 读的工作区相对路径 |
| `value` | 期望子串 / 精确文本 / JSON 值 / 数字，按 kind 解释 |
| `pattern` | 正则，`file_contains` 与 `shell`/`python` 的输出可改用它匹配 |
| `code` | `shell` 的命令或 `python` 的源码 |
| `key` | `file_json` 的点分路径，如 `a.b.0.c`，整数段索引列表 |
| `expect_exit` | `shell` / `python` 要求的退出码，默认 0 |
| `weight` | 分数权重，默认 1.0 |
| `timeout` | 需要运行程序的 kind 的秒数上限，默认 `RESULT_CHECK_TIMEOUT` 环境变量（60） |
| `description` | 报告里显示的说明 |
| `abs_tol` / `rel_tol` / `unit` | `answer_number` 的容差与单位后缀 |
| `query` / `db_path` / `expect_rows` / `ordered` | `sql_query` 的查询、SQLite 文件、期望行、是否按序比较 |
| `min_published` | `web_receipt` 要求的最早发布日期 |
| `theorem` / `lean_project` | `lean` 要求存在的声明名与 lake 项目目录 |

检查类型：

| kind | 读取 | 判定 |
|---|---|---|
| `file_exists` / `file_absent` | `path` | 文件是否存在 |
| `file_contains` | `path` 文本 | 含 `value` 子串，或匹配 `pattern`（`re.S`） |
| `file_equals` | `path` 文本 | `strip()` 后等于 `value` |
| `file_json` | `path` JSON | `key` 处的值等于 `value`（字符串两边 `strip()`） |
| `shell` / `python` | 在 episode 环境内运行 `code` | 退出码等于 `expect_exit`；再按 `pattern` 或 `value` 查输出 |
| `hidden_python` | 同 `python` | 与 `python` 判定相同；kind 名用于区分任务声明里不该让 agent 看到的检查 |
| `answer_contains` / `answer_equals` / `answer_one_of` / `answer_regex` | 最后一条 assistant 消息 | 含子串 / 相等 / 在 `value` 列表中 / 匹配 `pattern` |
| `answer_number` | 最后一条 assistant 消息 | 去掉 `unit` 后缀后是单个数字，`isclose(value, rel_tol, abs_tol)` |
| `sql_query` | `db_path` SQLite | 以只读连接执行 `query`，结果行与 `expect_rows` 比较，默认无序 |
| `web_receipt` | `ctx.receipts` | `value` 中每个 URL 都出现在搜索工具实际返回或抓取的记录里；设 `min_published` 时还要有不早于它的发布日期 |
| `lean` | 环境内编译 `path` | `lake env lean` 通过、输出不含 `sorry`、文件内有名为 `theorem` 的声明 |

### CheckContext 与运行位置

```python
from twinkle_agentic.verifier import CheckContext, run_checks

report = run_checks(checks, CheckContext(workspace, final_answer, env, episode_id, receipts))
```

- `workspace`：episode 写入的目录。`file_*` 与 `sql_query` 的路径解析后必须落在该目录内，越界记失败。
- `final_answer`：最后一条 assistant 消息的文本，`answer_*` 读取。
- `env` / `episode_id`：`shell` / `python` / `lean` 在 `env.run_script(episode_id, code, interpreter, timeout)` 内运行，看到的是 agent 留下的状态。`env=None` 时在 `workspace` 上退回 `LocalEnv` 的执行器，只在 episode 本身也在本地运行时才正确；`lean` 没有 env 直接记失败。无 env 时单次检查内存上限 2 GB。
- `receipts`：搜索工具在本 episode 内返回的记录，每条含 `urls: [{url, published}]`，供 `web_receipt`。

### CheckReport

```python
report = run_checks(checks, ctx, mode='fraction')   # 或 'all_or_nothing'
report.score          # 奖励
report.n_passed, report.n_total
report.all_passed     # n_total > 0 且全部通过
report.failures()     # ['<description>: <detail>', ...]
report.to_dict()
```

- `mode='fraction'`：通过项的权重和除以总权重，给部分分。`all_or_nothing`：全过 1.0，否则 0.0。
- 空检查列表记 0.0：忘记声明检查的任务不会显示为已解决。
- 单个检查抛异常记为该项失败，不中断整批评分。

`checks_from_dicts(list_of_dicts)` 把任务文件里的字典转成 `Check`。

### 在 Rollout 中

`MultiTurnRollout` 不再自行运行 checks：任务行的 `checks` 列随数据打包进轨迹的 `user_data`，由 `on_episode_end` 钩子在 episode 结束、env session 关闭之前读出并自行调 `run_checks`。钩子返回 `{'scores': [...], 'evidence': {...}}`，scores 按 `episode_end_weights` 加权折进 `rewards.env`，evidence 落盘为轨迹的 `episode_end` 列；钩子抛异常或返回形状非法时，该轨迹的 env 奖励置 None 并告警。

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

## 任务评分（rubric_score）

```python
from twinkle_agentic.verifier import score_task, score_tasks

result = score_task(statement, check, references)   # RubricResult
result.scores      # {'novelty': 0.67, 'usefulness': 1.0, 'complexity': 0.5}，未评的维度为 None
result.verdicts    # 每条标准的最终判定
result.pass_rates  # 每条标准的通过比例
result.ok          # 无错误且至少一个维度有分
result.error

results = score_tasks([{'statement': ..., 'check': ..., 'references': [...]}, ...], workers=8)
```

### 评分方式

- 内置 `CRITERIA` 共 9 条 `Criterion(dimension, text, is_hard, needs_references)`，分属 `novelty` / `usefulness` / `complexity`。每条按“PASS 为好”措辞；`is_hard` 的权重 3，其余 1。
- 一个维度的分是该维度各条判定按权重的通过比例，在 `[0, 1]` 之间。`needs_references=True` 的三条只在传了 `references` 时参与；没有参考集时 `novelty` 为 `None`，均值里自动排除，而不是按 0 拉低。
- judge 只输出 `<序号>: PASS|FAIL` 行，`parse_verdicts` 按序号而非位置读取，缺行记 `None`；`'1) yes'`、`'1. FAIL'` 这类写法都能读。
- 默认一票（`MAX_VOTES=1`）。把 `max_votes` 调大后，只有某维度落在中间 `margin=0.25` 区间内才追加投票，追加投票用 temperature 1.0。
- `max_tokens=256` 只限制可见输出；推理模型的思考长度由 `extra_body` 控制，例如 `{'thinking_budget': 512}`，否则 `LLM_BACKUP_TIMEOUT`（默认 120 s）可能截断。

### judge 配置

`score_task` 不传 `client` 时用 `LLM_BACKUP_MODEL`（或 `RUBRIC_MODEL`）、`LLM_BACKUP_API_KEY`、`LLM_BACKUP_BASE_URL`、`LLM_BACKUP_TIMEOUT`、`LLM_BACKUP_MAX_RETRIES` 环境变量构造 `OpenAI` 客户端，默认模型 `qwen3.8-max`。`client` 参数可传任何按 `api({'messages': ...}, sampling_params)` 调用的对象，用于测试。

`build_rubric_prompt(statement, check, references, criteria, reference_chars=600)` 返回发给 judge 的 messages，参考任务各截到 `reference_chars`。自定义标准时传 `criteria=`，`dimension` 取值决定聚合到哪个维度。

`score_task` 不抛异常：API 失败写入 `error`，分数为空。

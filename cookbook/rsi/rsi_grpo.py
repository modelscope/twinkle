"""RSI in one file: the model invents its own tasks, and that same work trains it.

One challenger batch, and everything it produced is used:

  1. AgenticChallenger acts in a workspace, writes a check script that verifies
     what it produced, then states the task someone else would be given.
  2. Each surviving statement is attempted ``num_solver_rollouts`` times to
     measure how hard it is; only tasks whose pass count lands inside
     ``pass_band`` are kept.
  3. Both halves of that are trained on, in the same optimizer step: the
     proposing episodes against the pass rate they achieved, the attempts against
     the task's own check script. Nothing is rolled out a second time.

Seeds are optional inspiration, not training data: what a round proposes *about*
comes from the seeders in ``seed/``, asked once per round and appended to the
challenger's opening instruction -- a keyword pool the model fills itself, and the
rows of a hub dataset read straight off with ``twinkle.Dataset``, no parquet to
prepare. A run adds a kind of variety by adding a seeder, not by teaching the
challenger about it.

Usage:
    python cookbook/rsi/rsi_grpo.py
    # Set SEED_DATASET and PASS_BAND below to use a seed dataset.
"""
import collections
import json
import os
import posixpath
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

if __name__ == '__main__' and len(sys.argv) > 1:
    raise SystemExit('RSI no longer accepts command-line arguments. Edit the settings in rsi_grpo.py '
                     'and set SANDBOX_TEMPLATE and SANDBOX_API_URL in the environment.')

# Resolve the checkout's cookbook for both direct and module invocation.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# One sample call in flight per workspace: the challenger runs one trajectory per
# job and holds a workspace for the whole of it, so a cap below ``NUM_ENVS``
# leaves workspaces standing still, waiting their turn at the sampler. Set here
# because the cap is read when vLLMSampler is defined, which is before there are
# any parsed arguments to read it from -- a run with more workspaces than this
# raises the variable too.
os.environ.setdefault('TWINKLE_SAMPLER_MAX_CONCURRENCY', '32')

import twinkle  # noqa: E402
from twinkle import DeviceGroup, DeviceMesh, Platform, get_device_placement, get_logger  # noqa: E402
from twinkle.advantage import compute_advantages  # noqa: E402
from twinkle.checkpoint_engine import CheckpointEngineManager  # noqa: E402
from twinkle.data_format import SamplingParams, Trajectory, user_data_get  # noqa: E402
from twinkle.dataset import Dataset, DatasetMeta  # noqa: E402
from twinkle.metric import CompletionRewardMetric  # noqa: E402
from twinkle.model import TransformersModel  # noqa: E402
from twinkle.processor import InputProcessor  # noqa: E402
from twinkle.sampler import vLLMSampler  # noqa: E402
from twinkle.template import Qwen3_5Template  # noqa: E402
from twinkle_agentic.challenger import AgenticChallenger, ChallengeBatch, check_script_judge  # noqa: E402
from twinkle_agentic.harness import MsAgent  # noqa: E402
from twinkle_agentic.protocol.api_sampler import APISampler  # noqa: E402
from twinkle_agentic.protocol.openai import OpenAI  # noqa: E402
from twinkle_agentic.rollout import MultiTurnRollout  # noqa: E402


def workspace_guard(workspace: str = '/workspace'):
    """RSI acceptance rule as an AgentEnv ``pre_tool_call`` gate.

    Writing outside the workspace is a legitimate AgentEnv ability, so forbidding
    it is not the env's job; here it is a property of *this task*. The check only
    reads ``workspace``, so a file written to an absolute path elsewhere (/tmp,
    /app, ...) is invisible to it and scores as empty. Refuse such a path with a
    tool error the model can act on, rather than let it pass silently. Gates
    write_file's ``path`` and a run_command ``cwd``; reads and everything else
    pass through.
    """
    ws = posixpath.normpath(workspace)

    def reject(path):
        if not path:
            return None
        p = str(path)
        resolved = posixpath.normpath(p if p.startswith('/') else posixpath.join(ws, p))
        if resolved == ws or resolved.startswith(ws + '/'):
            return None
        return (f'Error: refused {path!r} -- it is outside the workspace {ws!r}. '
                f'Put everything under {ws} (a relative path, or an absolute path '
                f'beginning with {ws}/); files written elsewhere are invisible to '
                f'the task check and do not count.')

    def pre_tool_call(tool_name, arguments):
        if tool_name == 'write_file':
            return reject(arguments.get('path'))
        if tool_name == 'run_command':
            return reject(arguments.get('cwd')) if arguments.get('cwd') else None
        return None

    return pre_tool_call

from cookbook.rsi.agentic import prompts as rsi_prompts  # noqa: E402
from cookbook.rsi.agentic.challenger import RsiChallenger  # noqa: E402
from cookbook.rsi.agentic.knowledge import KnowledgeCardSeeder, KnowledgeStore, TaskSeedSeeder  # noqa: E402
from cookbook.rsi.agentic.slot import SlotPool, build_slot_envs, configured_profiles, configured_world  # noqa: E402
from cookbook.rsi.agentic.task_bank import TaskBank  # noqa: E402
from cookbook.rsi.agentic.topic_profile import TopicProfiles  # noqa: E402
from cookbook.rsi.check import brittle_check_reason  # noqa: E402
from cookbook.rsi.seed import ChainSeeder, KeywordSeeder, Seeder, TrajectorySeeder  # noqa: E402
from cookbook.rsi.task_seed import TaskSeedStore  # noqa: E402

logger = get_logger()

# Cookbook configuration.
NUM_KEYWORDS = 0
KEYWORDS_GROUP_SIZE = 3
KEYWORD_RECYCLE = False
SWANLAB_PROJECT = os.environ.get('SWANLAB_PROJECT', '')
SWANLAB_MODE = os.environ.get('SWANLAB_MODE', 'local')
SWANLAB_EXPERIMENT = os.environ.get('SWANLAB_EXPERIMENT', '')
SWANLAB_LOG_DIR = os.environ.get('SWANLAB_LOG_DIR', 'outputs/swanlab')
MIXED_PRECISION = 'bf16'
VARIABLE_SEQ_LENGTHS = True
PADDING_FREE = False
GPU_MEMORY_UTILIZATION = 0.8
MAX_MODEL_LEN = None
RESUME_FROM_CHECKPOINT = None
RESUME_ONLY_MODEL = False
API_KEY = os.environ.get('LLM_BACKUP_API_KEY', '')
API_BASE = os.environ.get('LLM_BACKUP_BASE_URL', '')
API_CONCURRENCY = 32
API_THINKING_BUDGET = 4096
PASS_RATE_TARGET = 0.2
PASS_RATE_WIDTH = 0.3
MAX_EMPTY_ROUNDS = 0
CHECK_LANGUAGE = 'python'
CHECK_RETRIES = 1
PROBLEM_MAX_CHARS = 8192
SAVE_FAILED_ROLLOUTS = True

# ========== Configuration ==========
MODEL_ID = 'ms://Qwen/Qwen3.5-4B'
USE_MEGATRON = True

MODEL_GPUS = 4
SAMPLER_GPUS = 4
# The KL anchor, when there is one: frozen weights on their own GPUs.
REF_GPUS = 0
NUM_GPUS = MODEL_GPUS + SAMPLER_GPUS + REF_GPUS

MAX_NEW_TOKENS = 4096
# One bound for the whole loop: rollouts are encoded against it and a trajectory
# longer than it is not trained on. The measured value for a 4B policy on 4 trainer
# GPUs is 16384 -- the limit is vocab x length x 2 bytes of logits against whatever
# the card has left after the weights, so set MAX_LENGTH to match the hardware.
MAX_LENGTH = 8192
LEARNING_RATE = 1e-05
MAX_STEPS = 200
# Trajectories a challenger batch has to reach before it is trained on, and the
# solving side's share of them. Rounded to whole groups: with 8 rollouts a side,
# BATCH_SIZE = 128 at 0.5 is 8 proposing groups + 8 solving ones, the shape the
# earlier experiments ran.
BATCH_SIZE = 8
SOLVER_RATIO = 0.5
MINI_BATCH_SIZE = 8
MICRO_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 1
SAVE_STEPS = 50
OUTPUT_DIR = './output'
EPSILON = 0.2
# Off by default. Anything above zero needs REF_GPUS as well.
KL_BETA = 0.0

# ========== Challenger configuration ==========
# One workspace per concurrent job, for the challenger and the solver alike: a
# task built in one workspace and checked in another is a task nobody can pass.
NUM_ENVS = 32
WORKSPACE_ROOT = 'output/rsi/workspaces'
SAVE_DIR = 'output/rsi/proposals'
MAX_TURNS = 8

# Rollouts spent proposing, and rollouts spent measuring how hard the proposal is.
# The band is in attempt counts: a task no attempt solves is unverifiable, a task
# every attempt solves teaches nothing.
CHALLENGER_ROLLOUTS = 8
DIFFICULTY_ROLLOUTS = 8
PASS_BAND = (1, 7)

# The API backend, when there is one. Only the appended check-script and statement
# turns go through it; the acting turns stay on the policy being trained, since
# those are what the gradient comes from.
API_MODEL = os.environ.get('LLM_BACKUP_MODEL', '')

# One tool call per reply. A second call in the same reply is made blind -- the
# observation the first one produced does not exist yet when it is written.
ONE_CALL_PER_REPLY = True

# Optional. Empty means the topics the keyword seeder invents are the only variety.
SEED_DATASET = ''
SEED_SUBSET = ''
SEED_SPLIT = 'train'
SEED_LIMIT = 512

# Empty keeps every slot local, which has no isolation beyond a memory cap: the
# policy is being trained to run commands it wrote itself, in the trainer's own
# process tree. A template name switches every slot to its own microVM instead,
# and the workspace then lives inside the VM rather than under workspace_root.
SANDBOX_TEMPLATE = os.environ.get('SANDBOX_TEMPLATE', '')
SANDBOX_API_URL = os.environ.get('SANDBOX_API_URL', '')
SANDBOX_TIMEOUT = 900

# An agent framework's config hands the solving half over to that framework's own
# program: it is started on the task, works until it decides it is done, and the
# policy is trained on the requests it made to the endpoint this process serves.
# That is the agent deployment runs, tools and context management included. Off,
# the solver runs on the loop in this repo against the env's built-in three tools
# -- serviceable, and not what anything deploys. The proposing half is unaffected
# either way: it needs to interrupt the conversation to ask for a check script,
# which is exactly what an agent that owns its loop will not allow.
# Sandboxed runs only: the agent needs a machine of its own to work in.
AGENT_CONFIG = os.environ.get('RSI_AGENT_CONFIG', '')
AGENT_TIMEOUT = 1800
if AGENT_CONFIG and not SANDBOX_TEMPLATE:
    raise SystemExit('AGENT_CONFIG needs SANDBOX_TEMPLATE: the agent runs commands it '
                     'wrote itself, and a local workspace is the trainer\'s own process tree')

KEYWORD_PATH = 'output/rsi/keywords.jsonl'
KEYWORD_QUERIES = [
    'data files: parsing, reshaping, and summarising CSV/JSON/YAML on disk',
    'text processing: extracting, rewriting, and validating structured text',
    'small algorithms with a verifiable numeric answer',
    'command-line utilities that leave their result in a file',
]

# One audit line per trained trajectory, next to the proposals it came from.
REWARD_DUMP = os.path.join(SAVE_DIR, 'rewards.jsonl') if SAVE_DIR else ''

# Optional run artifacts; CLI schema is shared by all cookbooks.
KNOWLEDGE_CARDS = os.environ.get('TWINKLE_KNOWLEDGE_CARDS', '')
TASK_SEEDS = os.environ.get('TWINKLE_TASK_SEEDS', '')
KNOWLEDGE_SEED = int(os.environ.get('TWINKLE_KNOWLEDGE_SEED', '') or 0)
TASK_BANK_PATH = os.environ.get('TWINKLE_TASK_BANK', '')
if KNOWLEDGE_CARDS and TASK_SEEDS:
    raise SystemExit('set either TWINKLE_KNOWLEDGE_CARDS or TWINKLE_TASK_SEEDS, not both')
if KNOWLEDGE_SEED and not (KNOWLEDGE_CARDS or TASK_SEEDS):
    raise SystemExit('TWINKLE_KNOWLEDGE_SEED is set without a knowledge-card or task-seed bank: '
                     'a seed orders a bank, and there is no bank to order')


def create_seed_trajectories() -> List[Trajectory]:
    """Read seed rows off a hub dataset. Built in memory; nothing is written out.

    Seeds are read as inspiration for the challenger's prompt, not as training
    data, so no template, no encode, and no preprocessing pass: whatever the rows
    look like, the challenger only ever sees a summary of one of them.
    """
    if not SEED_DATASET:
        return []
    meta_kwargs: Dict[str, Any] = {'dataset_id': SEED_DATASET, 'split': SEED_SPLIT}
    if SEED_SUBSET:
        meta_kwargs['subset_name'] = SEED_SUBSET
    dataset = Dataset(DatasetMeta(**meta_kwargs))
    columns = dataset.dataset.column_names
    rows = dataset.dataset.to_list()[:SEED_LIMIT]

    seeds: List[Trajectory] = []
    for row in rows:
        if 'messages' in columns and row.get('messages'):
            seeds.append({'messages': row['messages']})
            continue
        text = next((row[key] for key in ('query', 'problem', 'prompt', 'instruction', 'text')
                     if row.get(key)), '')
        if text:
            seeds.append({'messages': [{'role': 'user', 'content': str(text)}]})
    logger.info(f'[rsi] {len(seeds)} seeds from {SEED_DATASET}')
    return seeds


def create_seeder(sampler, rollout_template, sampling_params, knowledge_store=None,
                  knowledge_seeder=None) -> Optional[Seeder]:
    """Combine an optional knowledge card, earlier tasks and fresh keywords."""
    seeders: List[Seeder] = []
    if knowledge_seeder is not None:
        seeders.append(knowledge_seeder)
    elif knowledge_store is not None:
        seeders.append(KnowledgeCardSeeder(knowledge_store))
    trajectories = create_seed_trajectories()
    if trajectories:
        # No summarizer: the rows are prompts, not episodes, and short enough to
        # hand over whole. One that quotes whole transcripts wants one.
        seeders.append(TrajectorySeeder(trajectories))
    # NUM_KEYWORDS = 0 turns the keyword pool off: no rollouts are spent inventing
    # topics before training, and with no seed dataset either the challenger just
    # proposes from scratch. Any positive count keeps the pool.
    if NUM_KEYWORDS > 0:
        seeders.append(
            KeywordSeeder(
                query=KEYWORD_QUERIES,
                backend=sampler,
                path=KEYWORD_PATH,
                num_keywords=NUM_KEYWORDS,
                keywords_group_size=KEYWORDS_GROUP_SIZE,
                recycle=KEYWORD_RECYCLE,
                template=rollout_template,
                sampling_params=sampling_params,
            ))
    if not seeders:
        return None
    return seeders[0] if len(seeders) == 1 else ChainSeeder(seeders)


class TrainingBatch:
    """The trainable part of one challenger batch: scored, then filtered.

    The challenger hands over groups, each member carrying its own reward, so the
    advantage is taken inside a group whatever that group's size -- proposals are
    grouped by the round they were proposed in, attempts by the task they attempted.

    A trajectory is dropped only after its group has been scored. Filtering first
    would leave the survivors of a group compared against a baseline that included
    what was removed. Every drop is counted under its reason: a batch that lost
    half its trajectories to one wiring fault and a batch that lost none read the
    same from the loss alone.
    """

    def __init__(self, batch: ChallengeBatch, max_length: int = MAX_LENGTH, filter_overlong: bool = False):
        self.inputs: List[Trajectory] = []
        self.old_logps: List[List[float]] = []
        self.advantages: List[float] = []
        self.rewards: List[float] = []
        self.lengths: List[int] = []
        self.keys: List[Tuple[str, str]] = []
        self.sides: collections.Counter = collections.Counter()
        self.skipped: collections.Counter = collections.Counter()
        self.rewards_by_side: Dict[str, List[float]] = collections.defaultdict(list)
        for members in list(batch.challenger) + list(batch.solver):
            if not members:
                continue
            # Read off the group rather than off which list it came in: the names are
            # the challenger's to choose, and they are what the audit lines are keyed by.
            data = members[0].get('user_data')
            side = user_data_get(data, 'side', '')
            group_id = user_data_get(data, 'group_id', '')
            rewards = [float(trajectory.get('rewards') or 0.0) for trajectory in members]
            if len(members) < 2:
                # The advantage would be the reward minus itself.
                self.skipped[f'{side}: group of 1'] += 1
                continue
            advantages = compute_advantages(
                rewards,
                num_generations=len(members),
                advantage_estimator='grpo',
                scale_rewards='group',
            )
            if all(abs(advantage) < 1e-9 for advantage in advantages):
                # Every member scored the same, so the group cancels out. Counted
                # because it is the one failure that looks like a successful step:
                # the update happens and moves nothing.
                self.skipped[f'{side}: group with no spread'] += 1
                continue
            for trajectory, reward, advantage in zip(members, rewards, advantages):
                if filter_overlong and (trajectory.get('truncated') or trajectory.get('stop_reason') == 'length'):
                    self.skipped[f'{side}: truncated'] += 1
                    continue
                self._add(trajectory, reward, advantage, side, group_id, max_length)

    def _add(self, trajectory: Trajectory, reward: float, advantage: float, side: str,
             group_id: str, max_length: int) -> None:
        labels = trajectory.get('labels') or []
        logprobs = trajectory.get('logprobs') or []
        trainable = sum(1 for label in labels if label != -100)
        if not logprobs:
            # Nothing for a new forward pass to be compared against, so GRPO has
            # no ratio. A sampler not returning logprobs is a wiring fault, not
            # attrition, which is why it is named rather than summed.
            self.skipped[f'{side}: no logprobs'] += 1
            return
        if not trainable:
            self.skipped[f'{side}: no trainable tokens'] += 1
            return
        if len(logprobs) != trainable:
            # Off by anything here pairs every logprob with the wrong token, and
            # the loss still comes out a plausible number.
            self.skipped[f'{side}: {len(logprobs)} logprobs != {trainable} trainable'] += 1
            return
        if len(trajectory.get('input_ids') or labels) > max_length:
            self.skipped[f'{side}: longer than max_length={max_length}'] += 1
            return
        self.inputs.append(trajectory)
        self.old_logps.append([logprob[0][1] for logprob in logprobs])
        self.advantages.append(advantage)
        self.rewards.append(reward)
        self.lengths.append(trainable)
        self.keys.append((side, group_id))
        self.sides[side] += 1
        self.rewards_by_side[side].append(reward)

    def __len__(self) -> int:
        return len(self.inputs)

    def mini_batches(self, size: int) -> Iterator[slice]:
        """Whole mini batches only, in order.

        ``forward_backward`` dispatches with 'slice_dp': it splits what it is given
        across every rank, and a batch that cannot hand each rank its own micro
        batch raises inside the dispatch, before the loss is ever reached. So a
        tail shorter than a mini batch is dropped here instead.
        """
        usable = len(self.inputs) - len(self.inputs) % size
        if usable < len(self.inputs):
            logger.warning(f'[rsi] dropping the last {len(self.inputs) - usable} trajectories, '
                           f'under the mini batch of {size}')
        for start in range(0, usable, size):
            yield slice(start, start + size)

    def head(self) -> str:
        """The first group, verbatim.

        A high reward carrying a negative advantage is a reordering bug between
        the rollout and the loss, and it is invisible in any average.
        """
        if not self.keys:
            return 'empty'
        first = self.keys[0]
        span = [i for i, key in enumerate(self.keys) if key == first]
        return (f'{first[0]} rewards={[round(self.rewards[i], 3) for i in span]} '
                f'advantages={[round(self.advantages[i], 3) for i in span]} '
                f'lens={[self.lengths[i] for i in span]}')

    def dump(self, path: str, step: int) -> None:
        """Append one audit line per trained trajectory. Reads, never changes."""
        if not path:
            return
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'a', encoding='utf-8') as handle:
            for index, trajectory in enumerate(self.inputs):
                data = trajectory.get('user_data')
                handle.write(
                    json.dumps(
                        {
                            'step': step,
                            'side': self.keys[index][0],
                            'group_id': self.keys[index][1],
                            'reward': round(self.rewards[index], 4),
                            'advantage': round(self.advantages[index], 4),
                            'len': self.lengths[index],
                            'n_pass': user_data_get(data, 'n_pass', None),
                            'passed': user_data_get(data, 'passed', None),
                            'outcome': user_data_get(data, 'outcome', ''),
                        },
                        ensure_ascii=False) + '\n')


def reference_logps(ref_model, inputs: List[Trajectory]) -> Optional[List[Any]]:
    """One row of per-token logps per input, or None when there is no anchor.

    ``forward_only`` collects the ranks into a single [N, L], padded to the longest
    sequence across them; the loss wants one row per sample, in input order. Rows go
    over whole: the padding is masked out there, and trimming it here would need a
    length this side does not have. The shape is asserted rather than coerced -- a
    mismatch is a dispatch fault, and the loss would take a wrong pairing and still
    come out a plausible number.
    """
    if ref_model is None:
        return None
    import torch
    logps = ref_model.forward_only(inputs=inputs, micro_batch_size=MICRO_BATCH_SIZE)['logps']
    if not isinstance(logps, torch.Tensor) or logps.dim() != 2 or logps.shape[0] != len(inputs):
        shape = tuple(logps.shape) if isinstance(logps, torch.Tensor) else type(logps).__name__
        raise RuntimeError(f'reference returned {shape} for {len(inputs)} inputs, expected one row each')
    return list(logps)


def optimizer_step(model, optim_step: int) -> int:
    """Step on whatever gradient has accumulated, and checkpoint if one is due.

    ``forward_backward`` neither steps nor zeroes, so the mini batches before this
    have simply been adding their gradients together.
    """
    model.clip_grad_and_step()
    optim_step += 1
    if optim_step % SAVE_STEPS == 0:
        model.save(f'rsi-grpo-checkpoint-{optim_step}', output_dir=OUTPUT_DIR)
    return optim_step


def build_device_groups(
    model_gpus: int = MODEL_GPUS,
    sampler_gpus: int = SAMPLER_GPUS,
    ref_gpus: int = REF_GPUS,
    *,
    device_type: Optional[str] = None,
) -> List[DeviceGroup]:
    """Build Ray device groups using the active accelerator platform (GPU/NPU)."""
    accelerator = device_type or Platform.get_platform().__name__
    groups = [
        DeviceGroup(name='model', ranks=list(range(model_gpus)), device_type=accelerator),
    ]
    if sampler_gpus:
        groups.append(
            DeviceGroup(name='sampler', ranks=list(range(model_gpus, model_gpus + sampler_gpus)),
                        device_type=accelerator))
    if ref_gpus:
        total = model_gpus + sampler_gpus + ref_gpus
        groups.append(
            DeviceGroup(name='ref', ranks=list(range(model_gpus + sampler_gpus, total)),
                        device_type=accelerator))
    return groups


def build_backup_api(
    rollout_template,
    *,
    api_model: str = API_MODEL,
    api_key: str = API_KEY,
    api_base: str = API_BASE,
    api_concurrency: int = API_CONCURRENCY,
    api_thinking_budget: int = API_THINKING_BUDGET,
) -> Tuple[Optional[APISampler], Optional[Dict[str, Any]]]:
    """Wrap the optional backup OpenAI client in an ``APISampler`` for appended turns."""
    if not api_model:
        return None, None
    api_kwargs = {'extra_body': {'thinking_budget': api_thinking_budget}} if api_thinking_budget > 0 else None
    client = OpenAI(
        api_model,
        api_key=api_key or None,
        base_url=api_base or None,
        concurrency=api_concurrency,
    )
    api = APISampler(client, rollout_template, appended_as='context', api_kwargs=api_kwargs)
    return api, api_kwargs


def build_solver_rollout(
    sampler,
    rollout_template,
    sampling_params: SamplingParams,
    *,
    env,
    agent_config: str = AGENT_CONFIG,
    agent_timeout: float = AGENT_TIMEOUT,
    max_turns: int = MAX_TURNS,
    check_language: str = CHECK_LANGUAGE,
    curriculum: Optional[Dict[str, Any]] = None,
) -> Optional[MultiTurnRollout]:
    """Build the harness-driven solver rollout when an agent config is set."""
    if not agent_config:
        return None
    extra = {
        key: curriculum[key]
        for key in ('stop_after_stuck_turns', 'max_trajectory_tokens')
        if curriculum and key in curriculum
    }
    return MultiTurnRollout(
        sampler,
        rollout_template,
        sampling_params=sampling_params,
        max_turns=max_turns,
        env=env,
        harness=MsAgent(config=agent_config, timeout=agent_timeout),
        on_episode_end=check_script_judge(check_language),
        **extra,
    )


def main():
    # Validate local artifacts before Ray starts or model weights are loaded.
    knowledge_store = KnowledgeStore(KNOWLEDGE_CARDS, KNOWLEDGE_SEED) if KNOWLEDGE_CARDS else None
    if knowledge_store is not None:
        logger.info(f'[rsi] knowledge bank: {len(knowledge_store.cards)} cards, '
                    f'sha256={knowledge_store.file_sha256[:16]}, seed={KNOWLEDGE_SEED}')
    task_bank = TaskBank(TASK_BANK_PATH) if TASK_BANK_PATH else None
    if task_bank is not None:
        if SAVE_DIR:
            task_bank.ingest_recorder(SAVE_DIR)
        logger.info(f'[rsi] task bank: {task_bank.stats()}')

    world = configured_world()
    topic_profiles = TopicProfiles() if os.environ.get('TWINKLE_TOPIC_AFFINITIES') else None
    profile_ids = configured_profiles(topic_profiles)
    knowledge_seeder = None
    if knowledge_store is not None:
        knowledge_seeder = KnowledgeCardSeeder(knowledge_store, prompt_fn=lambda card:
            rsi_prompts.FROM_PROVIDER.format(source_cue=card.source_cue, knowledge_packet=card.text))
    elif TASK_SEEDS:
        knowledge_seeder = TaskSeedSeeder(TaskSeedStore(TASK_SEEDS), seed=KNOWLEDGE_SEED)
    curriculum = {}
    if (world is not None or profile_ids or knowledge_seeder is not None or task_bank is not None
            or os.environ.get('TWINKLE_RSI_NOVELTY_SOURCE')):
        curriculum = dict(
            knowledge_seeder=knowledge_seeder, topic_profiles=topic_profiles,
            profile_ids=profile_ids, task_bank=task_bank,
            novelty_source=os.environ.get('TWINKLE_RSI_NOVELTY_SOURCE', 'computed'),
            novelty_floor=float(os.environ.get('TWINKLE_RSI_NOVELTY_FLOOR', '1.0')),
            novelty_cluster_quantile=float(os.environ.get('TWINKLE_RSI_NOVELTY_QUANTILE', '0.75')),
            novelty_tries=int(os.environ.get('TWINKLE_RSI_NOVELTY_TRIES', '3')),
            novelty_workers=API_CONCURRENCY,
            novelty_model=os.environ.get('TWINKLE_RSI_NOVELTY_MODEL') or API_MODEL or None,
            max_build_files=int(os.environ.get('TWINKLE_RSI_MAX_BUILD_FILES', '4')),
            stop_after_stuck_turns=int(os.environ.get('TWINKLE_RSI_STOP_AFTER_STUCK_TURNS', '2')),
            max_trajectory_tokens=int(os.environ.get('TWINKLE_RSI_MAX_TRAJECTORY_TOKENS', '0')) or None,
            overlong_budget=int(os.environ.get('TWINKLE_RSI_OVERLONG_BUDGET', '0')),
            overlong_buffer=int(os.environ.get('TWINKLE_RSI_OVERLONG_BUFFER', '4096')),
            overlong_max_penalty=float(os.environ.get('TWINKLE_RSI_OVERLONG_MAX_PENALTY', '1.0')),
        )
        RsiChallenger.validate_options(curriculum)
        if CHECK_LANGUAGE != 'python':
            raise ValueError('the sandbox RSI curriculum uses Python verifier scripts')
    if world is not None:
        logger.info(f'[rsi] host world at {world.root}: '
                    f'{len(world.schemas())} tool(s), backend={world.backend}')
    if profile_ids:
        logger.info(f'[rsi] rotating {NUM_ENVS} slot(s) over {len(profile_ids)} profile(s): '
                    f'{", ".join(profile_ids)}')

    device_groups = build_device_groups(MODEL_GPUS, SAMPLER_GPUS, REF_GPUS)
    model_mesh = DeviceMesh.from_sizes(world_size=MODEL_GPUS, dp_size=MODEL_GPUS)
    sampler_mesh = DeviceMesh.from_sizes(world_size=SAMPLER_GPUS, dp_size=SAMPLER_GPUS)
    ref_mesh = DeviceMesh.from_sizes(world_size=REF_GPUS, dp_size=REF_GPUS) if REF_GPUS else None
    twinkle.initialize(mode='ray', nproc_per_node=NUM_GPUS, groups=device_groups, lazy_collect=False)

    # The dashboard, if one was asked for. Init once: a second call raises.
    swan = None
    if SWANLAB_PROJECT and SWANLAB_MODE != 'disabled':
        import swanlab
        swanlab.init(project=SWANLAB_PROJECT,
                     experiment_name=SWANLAB_EXPERIMENT or None,
                     logdir=SWANLAB_LOG_DIR,
                     mode=SWANLAB_MODE)
        swan = swanlab

    # The actor. Full-parameter: no adapter is added, so every weight is trained and
    # the whole model is what gets pushed to the sampler. The trained weights stay
    # fp32 either way -- Megatron keeps fp32 master weights under mixed_precision,
    # the Transformers path is asked for fp32 directly. GRPO's ratio is the difference
    # of two log-probabilities of the same token, and at bf16 that difference is
    # mostly the rounding.
    if USE_MEGATRON:
        from twinkle.model.megatron import MegatronModel
        model = MegatronModel(model_id=MODEL_ID, device_mesh=model_mesh, remote_group='model',
                              mixed_precision=MIXED_PRECISION,
                              variable_seq_lengths=VARIABLE_SEQ_LENGTHS)
        model.set_optimizer('default', lr=LEARNING_RATE)
        model.set_lr_scheduler('default', lr_decay_steps=MAX_STEPS, max_lr=LEARNING_RATE)
    else:
        model = TransformersModel(model_id=MODEL_ID, device_mesh=model_mesh, remote_group='model',
                                  torch_dtype='float32')
        model.set_optimizer('AdamW', lr=LEARNING_RATE)
        model.set_lr_scheduler('CosineAnnealingLR', T_max=MAX_STEPS, eta_min=0)
    if KL_BETA > 0 and not REF_GPUS:
        raise RuntimeError(f'KL_BETA {KL_BETA} needs ref_logps to act on, and there is no '
                           f'reference model without REF_GPUS. Set one, or set '
                           f'KL_BETA 0.')
    model.set_loss('GRPOLoss', epsilon=EPSILON, beta=KL_BETA)
    model.set_processor(InputProcessor, padding_free=PADDING_FREE)
    # 'raise', not the rollout template's 'delete': inputs / old_logps / advantages
    # are handed to forward_backward as parallel lists, so a row dropped during
    # encoding would pair every later row with someone else's advantage. Nothing
    # oversized reaches here anyway -- TrainingBatch drops it against the same
    # max_length -- so this firing means that filter was bypassed.
    model.set_template('Qwen3_5Template', model_id=MODEL_ID, max_length=MAX_LENGTH,
                       enable_thinking=True, truncation_strategy='raise')
    # Observability: approx_kl / clip_ratio / entropy per step. approx_kl at the
    # first inner step also reconciles the sampler's logps against the trainer's,
    # which is the check for whether the weight sync actually landed.
    model.add_metric('GRPOMetric', is_training=True, epsilon=EPSILON)

    sampler = vLLMSampler(
        model_id=MODEL_ID,
        engine_args={
            'gpu_memory_utilization': GPU_MEMORY_UTILIZATION,
            'max_model_len': MAX_MODEL_LEN or MAX_LENGTH,
        },
        device_mesh=sampler_mesh,
        remote_group='sampler',
    )
    # 'delete' here, as on the rollout template: an over-long prompt costs one
    # rollout, and taking down the run for it is the more expensive answer.
    sampler.set_template('Qwen3_5Template', model_id=MODEL_ID, max_length=MAX_LENGTH,
                         enable_thinking=True, truncation_strategy='delete')
    # The KL anchor: frozen weights, forward only, no optimizer. Same template and
    # processor as the actor, so the logps it returns line up token for token with
    # the actor's own forward. bf16 is enough for a term only compared against itself.
    ref_model = None
    if REF_GPUS:
        if USE_MEGATRON:
            from twinkle.model.megatron import MegatronModel
            ref_model = MegatronModel(model_id=MODEL_ID, device_mesh=ref_mesh, remote_group='ref',
                                      mixed_precision=MIXED_PRECISION,
                                      variable_seq_lengths=VARIABLE_SEQ_LENGTHS)
        else:
            ref_model = TransformersModel(model_id=MODEL_ID, device_mesh=ref_mesh, remote_group='ref')
        # advantages=None on this path, so GRPOLoss short-circuits to a zero loss and
        # only the logps are harvested.
        ref_model.set_loss('GRPOLoss', epsilon=EPSILON)
        ref_model.set_processor(InputProcessor, padding_free=PADDING_FREE)
        # 'raise' for the actor's reason, and one more: the rows this returns are
        # zipped with the actor's own forward, so a row missing on one side only
        # would anchor the KL of every token after it to the wrong sequence.
        ref_model.set_template('Qwen3_5Template', model_id=MODEL_ID, max_length=MAX_LENGTH,
                               enable_thinking=True, truncation_strategy='raise')

    ckpt_manager = CheckpointEngineManager(model=model, sampler=sampler)

    optim_step = 0
    if RESUME_FROM_CHECKPOINT:
        state = model.resume_from_checkpoint(RESUME_FROM_CHECKPOINT,
                                             resume_only_model=RESUME_ONLY_MODEL)
        # There is no dataloader to skip forward: the tasks this loop trains on do
        # not exist yet. Only the step counter carries over, so the schedule and
        # MAX_STEPS mean the same thing across a restart.
        optim_step = int(state.get('cur_step') or 0)
        logger.info(f'[rsi] resumed {RESUME_FROM_CHECKPOINT} at step {optim_step}')

    # The local template every rollout encodes with. 'delete' rather than a
    # truncation: half an episode teaches the wrong lesson about its own reward.
    rollout_template = Qwen3_5Template(MODEL_ID, max_length=MAX_LENGTH, enable_thinking=True,
                                       truncation_strategy='delete')
    # Stopping at the end of a tool call is what keeps a reply to one call: the
    # second one would be answered with an observation the model never saw. The
    # marker comes from the template, since the format belongs to the model and
    # not to this script -- a format that has none gets no stop. The stop string
    # stays in the output, or every turn trains on an unclosed block.
    tool_call_stop = rollout_template.tool_call_stop if ONE_CALL_PER_REPLY else None
    sampling_params = SamplingParams(max_tokens=MAX_NEW_TOKENS, num_samples=1, logprobs=1,
                                     temperature=1.0, top_p=0.95,
                                     stop=[tool_call_stop] if tool_call_stop else None,
                                     include_stop_str_in_output=bool(tool_call_stop))

    # No model configured keeps the whole loop local. The thinking budget rides in
    # extra_body because it is a provider extension rather than part of the
    # chat-completions body, and it is worth setting: a reasoning model left
    # uncapped spends thousands of tokens on a reply of a few lines, and the calls
    # then time out under concurrency.
    api, api_kwargs = build_backup_api(
        rollout_template,
        api_model=API_MODEL,
        api_key=API_KEY,
        api_base=API_BASE,
        api_concurrency=API_CONCURRENCY,
        api_thinking_budget=API_THINKING_BUDGET,
    )

    # The task factory: act, verify, describe, then keep only what lands in band.
    # One workspace per concurrent job either way, and how many there are is how
    # many jobs run at once; each episode's workspace is seeded by its profile's
    # setup manifest when the episode opens, before its first tool call.
    envs = build_slot_envs(num_envs=NUM_ENVS,
                           sandbox_template=SANDBOX_TEMPLATE,
                           sandbox_api_url=SANDBOX_API_URL,
                           sandbox_timeout=SANDBOX_TIMEOUT,
                           workspace_root=WORKSPACE_ROOT,
                           pre_tool_call=workspace_guard(),
                           world=world,
                           profile_ids=profile_ids)
    # Share one Env/SlotPool across proposing and solving so concurrent jobs stay
    # bounded by NUM_ENVS and never double-lease a sandbox slot.
    shared_env = envs[0] if len(envs) == 1 else SlotPool(envs)
    # The solving half, when an agent program owns it: MultiTurnRollout runs MsAgent
    # inside the episode's env session against its in-process PolicyEndpoint and grades
    # the workspace via check_script_judge before closing the session.
    solver_rollout = build_solver_rollout(
        sampler,
        rollout_template,
        sampling_params,
        env=shared_env,
        curriculum=curriculum,
    )
    challenger_class = RsiChallenger if curriculum else AgenticChallenger
    challenger = challenger_class(
        sampler,
        env=shared_env,
        seed_fn=create_seeder(sampler, rollout_template, sampling_params, knowledge_seeder=knowledge_seeder),
        solver_rollout=solver_rollout,
        num_challenger_rollouts=CHALLENGER_ROLLOUTS,
        num_solver_rollouts=DIFFICULTY_ROLLOUTS,
        pass_band=PASS_BAND,
        pass_rate_target=PASS_RATE_TARGET,
        pass_rate_width=PASS_RATE_WIDTH,
        max_empty_rounds=MAX_EMPTY_ROUNDS,
        check_language=CHECK_LANGUAGE,
        check_retries=CHECK_RETRIES,
        problem_max_chars=PROBLEM_MAX_CHARS,
        brittle_check_fn=brittle_check_reason,
        api=api,
        save_dir=SAVE_DIR,
        save_failed_rollouts=SAVE_FAILED_ROLLOUTS,
        # Passed through to the challenger's own MultiTurnRollout.
        template=rollout_template,
        sampling_params=sampling_params,
        max_turns=MAX_TURNS,
        **({'api_kwargs': api_kwargs} if curriculum else {}),
        **curriculum,
    )
    metrics = CompletionRewardMetric()
    logger.info(get_device_placement())

    # The sync straddles the loop: the challenger draws the next batch as soon as
    # the loop asks for it, so the weights it proposes with are the ones this line
    # pushed, not the ones from the step before. Full weights, no adapter.
    ckpt_manager.sync_weights(merge_and_sync=True)
    sampler.reset_prefix_cache()

    for batch in challenger(BATCH_SIZE, solver_ratio=SOLVER_RATIO):
        if optim_step >= MAX_STEPS:
            break
        metrics.reset()
        if task_bank is not None and SAVE_DIR:
            task_bank.ingest_recorder(SAVE_DIR)
        data = TrainingBatch(batch, filter_overlong=bool(curriculum) and
                             os.environ.get('TWINKLE_RSI_OVERLONG_FILTER', '0') != '0')
        logger.info(f'[Step {optim_step}] {len(batch.challenger)} proposal groups + '
                    f'{len(batch.solver)} attempt groups, {len(batch)} trajectories, '
                    f'{len(data)} trainable {dict(data.sides)}')
        for note, count in sorted(data.skipped.items()):
            logger.warning(f'[rsi] skipped: {note} x{count}')
        if len(data) < MINI_BATCH_SIZE:
            logger.warning(f'[Step {optim_step}] {len(data)} trainable trajectories is under one '
                           f'mini batch ({MINI_BATCH_SIZE}); skipping this batch')
            ckpt_manager.sync_weights(merge_and_sync=True)
            sampler.reset_prefix_cache()
            continue
        logger.info(f'[group0] {data.head()}')
        data.dump(REWARD_DUMP, optim_step + 1)
        metrics.accumulate(completion_lengths=data.lengths, rewards=dict(data.rewards_by_side))

        pending = 0
        for window in data.mini_batches(MINI_BATCH_SIZE):
            model.forward_backward(
                inputs=data.inputs[window],
                old_logps=data.old_logps[window],
                advantages=data.advantages[window],
                ref_logps=reference_logps(ref_model, data.inputs[window]),
                micro_batch_size=MICRO_BATCH_SIZE,
            )
            pending += 1
            if pending < GRADIENT_ACCUMULATION_STEPS:
                continue
            optim_step, pending = optimizer_step(model, optim_step), 0
            if optim_step >= MAX_STEPS:
                break
        if pending:
            # The weights go to the sampler below, so a gradient held back here
            # would be applied to data drawn from weights that no longer exist.
            optim_step = optimizer_step(model, optim_step)

        log_dict = metrics.calculate()
        log_dict.update(model.calculate_metric(is_training=True))
        high_kl = log_dict.pop('_high_kl_records', None)
        log_dict['kept_tasks'] = f'{challenger.n_kept}/{challenger.n_proposed}'
        log_dict['trained'] = dict(data.sides)
        logger.info(f'[Step {optim_step}/{MAX_STEPS}] {log_dict}')
        if high_kl:
            logger.warning(f'[rsi] {len(high_kl)} sequences disagree with the sampler logps; '
                           f'this batch may not be from these weights')
        if swan is not None:
            swan.log({key: value for key, value in log_dict.items() if isinstance(value, (int, float))},
                     step=optim_step)

        ckpt_manager.sync_weights(merge_and_sync=True)
        sampler.reset_prefix_cache()

        if isinstance(knowledge_seeder, TaskSeedSeeder):
            knowledge_seeder.set_epoch(optim_step)

    # The final batch may exit before the per-iteration ingest.
    if task_bank is not None and SAVE_DIR:
        added = task_bank.ingest_recorder(SAVE_DIR)
        logger.info(f'[rsi] task bank final ingest: +{added}, {task_bank.stats()}')

    challenger.close()
    if solver_rollout is not None:
        solver_rollout.close()
    logger.info(f'Training completed. optim_steps={optim_step}')
    model.save('rsi-grpo-checkpoint', output_dir=OUTPUT_DIR)


if __name__ == '__main__':
    main()

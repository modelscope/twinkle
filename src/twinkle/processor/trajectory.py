# Copyright (c) ModelScope Contributors. All rights reserved.
"""Model-free trajectory transforms; field contracts live in ``twinkle.data_format.trajectory``.

Transforms return ``(new_trajs, summary)`` on copies -- nothing mutates an already-published
ObjectRef; the caller replaces its old references with the new ones.
"""
import copy
import numpy as np
import torch
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from twinkle import remote_class, remote_function
from twinkle.data_format import Trajectory, ground_truth, turn_token_spans, validate_trajectory


def response_positions(feature: Dict[str, Any]) -> List[int]:
    """Indices of the trainable (response) tokens in ``feature`` (``labels != -100``) -- the exact
    frame the loss mask uses, so scores extracted here align one-to-one with the per-token loss.
    """
    labels = feature.get('labels')
    if labels is None:
        return []
    if isinstance(labels, torch.Tensor):
        mask = labels != -100
        completion_mask = feature.get('completion_mask')
        if completion_mask is not None:
            mask = mask & (completion_mask != 0)
        return torch.nonzero(mask.reshape(-1), as_tuple=True)[0].tolist()
    mask = np.asarray(labels) != -100
    completion_mask = feature.get('completion_mask')
    if completion_mask is not None:
        mask = mask & (np.asarray(completion_mask) != 0)
    return np.flatnonzero(mask).tolist()


def batch_summary(trajs: Sequence[Trajectory]) -> Dict[str, Any]:
    """Light batch facts only: row identity, lengths, versions, truncation -- never payloads
    (except the named ORM score column consumers need for reward metrics).
    """
    response_lengths = [len(traj.get('response_token_ids') or ()) for traj in trajs]
    prompt_lengths = [(len(traj.get('input_ids') or ()) - length if traj.get('input_ids') is not None else 0)
                      for traj, length in zip(trajs, response_lengths)]
    versions = sorted({v for v in (traj.get('policy_version') for traj in trajs) if v is not None})
    truncated = [bool(traj.get('truncated')) for traj in trajs]
    # Named ORM score column (scorer name -> one value per row): the one payload-adjacent
    # statistic consumers need for reward metrics without materialising trajectories.
    orm_scores: Dict[str, List[Any]] = {}
    for traj in trajs:
        for name, value in ((traj.get('rewards') or {}).get('orm') or {}).items():
            orm_scores.setdefault(name, []).append(value)
    return {
        'num_rows': len(trajs),
        'episode_ids': [traj.get('episode_id') for traj in trajs],
        'prompt_lengths': prompt_lengths,
        'response_lengths': response_lengths,
        'response_length_min': min(response_lengths) if response_lengths else 0,
        'response_length_max': max(response_lengths) if response_lengths else 0,
        'response_length_sum': sum(response_lengths),
        'policy_versions': versions,
        'truncated': truncated,
        'num_truncated': sum(truncated),
        'turns': [traj.get('turns') for traj in trajs],
        'orm_scores': orm_scores,
    }


@remote_class()
class TrajectoryUpdate:
    """The remote carrier for field write-back: scored rewards and identity onto the trajectories."""

    @remote_function(execute='first', collect='first', lazy_collect=False, stash=True)
    def expand_prompts(self, batch, *, num_generations: int = 1, sampling_params=None):
        """Expand prompt groups at the data boundary, with distinct identities for every episode."""
        import uuid

        from twinkle.data_format import attach_user_data

        rows = batch.get('rows', []) if isinstance(batch, dict) else batch
        if not isinstance(rows, list) or not rows:
            raise ValueError('Generation requires a non-empty list of prompt rows.')
        if num_generations < 1:
            raise ValueError('num_generations must be positive.')
        expanded = []
        for prompt in rows:
            group_key = uuid.uuid4().int
            for sample_index in range(num_generations):
                row = dict(prompt)
                row.update(episode_id=uuid.uuid4().hex, group_key=group_key, sample_index=sample_index)
                if sampling_params:
                    row = attach_user_data(row, sampling_params=sampling_params)
                expanded.append(row)
        return expanded

    @remote_function(execute='first', collect='first', lazy_collect=False, stash=True)
    def pad_rows(self, template: Trajectory, *, pad_count: int) -> List[Trajectory]:
        """Inert DP pad rows: marked copies of one real row for the remainder slots.

        Pad rows copy a real row's encoded features so fixed micro-batch lanes stay equal per
        rank; marker fields let advantage stats and the training-side strip drop them without
        inspecting content. Stashed element-wise as object references.
        """
        if pad_count < 1:
            raise ValueError('pad_rows requires a positive pad count.')
        rows = []
        for index in range(pad_count):
            row = dict(template)
            row['episode_id'] = f'__dp_pad_{index}'
            row['group_key'] = f'__dp_pad_{index}'
            row['_dp_pad'] = True
            row.pop('advantages', None)
            row.pop('returns', None)
            rows.append(row)
        return rows

    @remote_function(execute='first', collect='first', lazy_collect=False, stash=(0, 1))
    def score(self, trajs: List[Trajectory], *, scorers: Sequence[Tuple[str, Callable]]):
        """Score named columns once and publish trajectories, score rows, and light metrics."""
        from concurrent.futures import Future

        if not trajs:
            raise ValueError('Scoring requires a non-empty trajectory batch.')
        if not scorers:
            raise ValueError('Scoring requires at least one named scorer.')
        rows = [dict(traj) for traj in trajs]
        values = {}
        invalid = 0
        names = [str(name) for name, _ in scorers]
        if len(names) != len(set(names)):
            raise ValueError('Scorer column names must be unique.')
        for name, (_, scorer) in zip(names, scorers):
            if not callable(scorer):
                raise TypeError(f'Scorer {name!r} is not callable.')
            has_column = [name in ((traj.get('rewards') or {}).get('orm') or {}) for traj in trajs]
            if all(has_column):
                column = [traj['rewards']['orm'][name] for traj in trajs]
            elif any(has_column):
                raise ValueError(f'Scorer {name!r} has scored only part of the batch.')
            else:
                result = scorer(trajs)
                if isinstance(result, Future):
                    result = result.result()
                column = list(result)
                if len(column) != len(trajs):
                    raise ValueError(f'Scorer {name!r} returned {len(column)} scores for {len(trajs)} rows.')
            for row, value in zip(rows, column):
                rewards = dict(row.get('rewards') or {})
                orm = dict(rewards.get('orm') or {})
                orm[name] = value
                rewards['orm'] = orm
                row['rewards'] = rewards
            finite = [float(value) for value in column if value is not None and value == value]
            invalid += len(column) - len(finite)
            values[name] = sum(finite) / len(finite) if finite else None
        scores = self.score_rows(rows)
        return rows, scores, {'values': values, 'invalid_count': invalid}

    @staticmethod
    def score_rows(trajs: Sequence[Trajectory]) -> List[Dict[str, Any]]:
        """Extract the estimator's score-row contract at the data compute boundary."""
        return [{
            'rewards': dict(traj.get('rewards') or {}),
            'prm_segments': traj.get('prm_segments')
        } for traj in trajs]

    @remote_function(execute='first', collect='first', lazy_collect=False, stash=(0, ))
    def update(
        self, trajs: List[Trajectory], *, updates: List[Dict[str, Any]],
        merge_fields: Sequence[str] = ()) -> Tuple[List[Trajectory], Dict[str, Any]]:
        """Write fields onto copies of ``trajs`` and return ``(new_trajs, summary)``.

        ``updates`` aligns row for row with ``trajs``; a mismatched count or a field update that
        breaks the response-frame contract (token-level fields must match each row's response
        width) fails loudly instead of silently miswriting.
        """
        if updates is None or len(updates) != len(trajs):
            raise ValueError(f'updates ({0 if updates is None else len(updates)}) must match '
                             f'the trajectory rows ({len(trajs)})')
        new_trajs = []
        for traj, row_updates in zip(trajs, updates):
            merged = dict(traj)
            for key, value in (row_updates or {}).items():
                if key in merge_fields:
                    value = {**(merged.get(key) or {}), **(value or {})}
                merged[key] = value
            validate_trajectory(merged)
            new_trajs.append(merged)
        return new_trajs, batch_summary(new_trajs)


@remote_class()
class TrajectoryFilter:
    """The remote carrier for row selection: one caller-supplied rule picks the rows that train."""

    @remote_function(execute='first', collect='first', lazy_collect=False, stash=(0, 1, 2))
    def select_scored(self,
                      trajs: List[Trajectory],
                      *,
                      mode: str = 'threshold',
                      num_generations: int = 8,
                      top_k: int = 1,
                      threshold: float = 0.0,
                      signals: Sequence[Tuple[str, Any]] = (),
                      scores: Optional[List[Dict[str, Any]]] = None):
        """Apply one score-based selection to trajectories, model channels, and score rows."""
        from twinkle.data_format.output import select_model_output

        if not trajs:
            raise ValueError('Selection requires a non-empty trajectory batch.')
        column_sets = {tuple(sorted((traj.get('rewards') or {}).get('orm') or {})) for traj in trajs}
        if len(column_sets) != 1 or len(next(iter(column_sets))) != 1:
            raise ValueError('Selection requires exactly one consistent named ORM column.')
        name = next(iter(column_sets))[0]
        rewards = [traj['rewards']['orm'][name] for traj in trajs]
        # Collected segments of one episode are selected together, never ranked as independent samples.
        episodes = {}
        for index, traj in enumerate(trajs):
            episode_id = traj.get('episode_id')
            key = ('episode', episode_id) if episode_id is not None else ('row', index)
            episodes.setdefault(key, []).append(index)
        units = list(episodes.values())
        unit_rewards = []
        for indices in units:
            values = [rewards[index] for index in indices]
            finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
            if finite and (len(finite) != len(values) or any(value != finite[0] for value in finite)):
                raise ValueError('Collected segments of an episode must carry the same outcome score.')
            unit_rewards.append(finite[0] if finite else None)
        if mode in ('best_of_n', 'top_k'):
            count = 1 if mode == 'best_of_n' else top_k
            if num_generations < 1 or count < 1:
                raise ValueError('Selection group width and top_k must be positive.')
            groups = {}
            for index, indices in enumerate(units):
                group_key = trajs[indices[0]].get('group_key')
                key = ('group', group_key) if group_key is not None else ('block', index // num_generations)
                groups.setdefault(key, []).append(index)
            selected = []
            for group in groups.values():
                valid = [index for index in group if unit_rewards[index] is not None]
                selected.extend(sorted(valid, key=lambda index: -unit_rewards[index])[:count])
        elif mode == 'threshold':
            selected = [index for index, value in enumerate(unit_rewards) if value is not None and value >= threshold]
        else:
            raise ValueError(f'Unknown selection mode {mode!r}.')
        keep = sorted(index for unit in selected for index in units[unit])
        rows = [trajs[index] for index in keep]
        if scores is None:
            scores = TrajectoryUpdate.score_rows(trajs)
        if len(scores) != len(trajs):
            raise ValueError('Score rows must align with the trajectory batch before selection.')
        lanes = [select_model_output(value, keep, len(trajs)) for _, value in signals]
        summary = {'values': {'kept': len(keep), 'dropped': len(trajs) - len(keep)}, 'invalid_count': 0}
        return rows, lanes, [scores[index] for index in keep], summary

    @remote_function(execute='first', collect='first', lazy_collect=False, stash=(0, ))
    def select(self,
               trajs: List[Trajectory],
               *,
               indices: Optional[List[int]] = None,
               where: Optional[Callable[[Trajectory], bool]] = None) -> Tuple[List[Trajectory], Dict[str, Any]]:
        """Select rows by ``indices`` or a ``where`` rule as ``(kept, summary)``.

        ``where`` runs in the worker on materialised rows and may read any trajectory field.
        The summary also describes the original batch; ``indices`` reports the kept rows so a
        row-aligned side column can be sliced to match.
        """
        if indices is not None and where is not None:
            raise ValueError('select takes one rule: indices or where, not both.')
        if indices is None:
            if where is None:
                indices = list(range(len(trajs)))
            else:
                indices = [i for i, traj in enumerate(trajs) if where(traj)]
        seen = set()
        for index in indices:
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(trajs):
                raise ValueError(f'select index {index!r} is not a valid row of {len(trajs)}')
            if index in seen:
                raise ValueError(f'select index {index!r} repeats: selection must be unique')
            seen.add(index)
        kept = [trajs[index] for index in indices]
        summary = dict(batch_summary(kept))
        summary['num_dropped'] = len(trajs) - len(kept)
        # Which rows survived, in delivery order: a caller holding a row-aligned side column (the
        # driver's score rows) slices it with these to match the rows that train.
        summary['indices'] = list(indices)
        return kept, summary


# ------------------------------------------------------------ privileged teacher view

_MULTIMODAL_KEYS = ('images', 'videos', 'audios', 'tools', 'objects', 'chat_template_kwargs')

# What a privileged row inherits from its student trajectory: identity and the original response
# ids (the encode-and-check tail guarantees the re-encoded tokens are exactly those ids).
_PRIVILEGED_KEYS = ('episode_id', 'group_key', 'policy_version', 'role', 'response_token_ids', 'tokenizer_fingerprint',
                    'teacher_prompt', 'teacher_images')


def encode_privileged_view(
    template: Any,
    messages: List[dict],
    response_ids: List[int],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Encode a privileged teacher view (``messages`` carrying the shared ``response_ids``) and assert alignment.

    Encoded in ``train`` mode with ``add_eos=False`` so the assistant turn is exactly ``response_ids``;
    the encoded feature must score the SAME response tokens (count and per-position labels), else a
    hard error -- a template/tokenizer drift would silently grade different tokens.
    """
    if template is None:
        raise ValueError('teacher_prompt requires a template to build the privileged teacher view.')
    extra = extra or {}
    row: Dict[str, Any] = {'messages': messages, 'add_eos': False}
    for key in _MULTIMODAL_KEYS:
        if extra.get(key) is not None:
            row[key] = extra[key]
    teacher_template = copy.copy(template)
    teacher_template.set_mode('train')
    feature = teacher_template.encode(row)
    positions = response_positions(feature)
    if len(positions) != len(response_ids):
        raise RuntimeError('teacher_prompt encoding changed the response-token count; teacher and student must '
                           'share a tokenizer and score exactly the same response tokens.')
    labels = feature.get('labels')
    if labels is not None and any(labels[pos] != token for pos, token in zip(positions, response_ids)):
        raise RuntimeError('teacher_prompt encoding changed the response tokens; the teacher view must pin the '
                           "student's exact sampled tokens.")
    return feature


def encode_privileged_feature(template: Any,
                              prompt_messages: List[dict],
                              teacher_prompt: Any,
                              response_ids: List[int],
                              extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Encode one single-turn privileged teacher view.

    Replaces the FIRST user turn's content with ``teacher_prompt``, appends the assistant turn
    carrying the student's response ids verbatim, then delegates the encode-and-align-check tail
    to :func:`encode_privileged_view`.
    """
    messages = [dict(message) for message in prompt_messages]
    if messages and messages[-1].get('role') == 'assistant':
        messages = messages[:-1]
    for message in messages:
        if message.get('role') == 'user':
            if teacher_prompt is not None:
                message['content'] = teacher_prompt
            break
    else:
        raise ValueError('teacher_prompt requires a user turn in the prompt to carry the privileged context.')
    messages.append({'role': 'assistant', 'content': list(response_ids)})
    return encode_privileged_view(template, messages, response_ids, extra)


def _messages_with_token_ids(messages: List[dict], response_ids: List[int], encoded: Dict[str, Any]) -> List[dict]:
    """Splice each assistant turn's exact sampled tokens back into the messages.

    Turns carry ids verbatim (re-encoding text can drift to different ids); ``turn_token_spans``
    splits ``response_ids`` per assistant turn, newest slice to newest assistant message.
    """
    turn_token_ids = [list(response_ids[start:end]) for start, end in turn_token_spans(encoded)]
    result = [dict(message) for message in messages]
    completion_index = 0
    for message in reversed(result):
        if message.get('role') != 'assistant':
            continue
        if completion_index >= len(turn_token_ids):
            break
        ids = turn_token_ids[-1 - completion_index]
        message['content'] = {'token_ids': ids, 'loss_scale': [1] * len(ids)}
        completion_index += 1
    if completion_index != len(turn_token_ids):
        raise RuntimeError(f'multi-turn messages contain {completion_index} generated assistant turns, but the '
                           f'trajectory has {len(turn_token_ids)} trainable token runs. A run-splitting mismatch '
                           'means an assistant turn produced no trainable token (an empty generation) or a '
                           'completion_mask split one turn in two.')
    return result


def has_privileged_context(traj: Trajectory) -> bool:
    """Whether this row carries a privileged prompt or image override."""
    teacher_prompt = ground_truth(traj, 'teacher_prompt') or traj.get('teacher_prompt')
    teacher_images = ground_truth(traj, 'teacher_images')
    if teacher_images is None:
        teacher_images = traj.get('teacher_images')
    return bool(teacher_prompt) or teacher_images is not None


@remote_class(execute='first')
class PrivilegedView:
    """Re-encode each response under its privileged ``teacher_prompt`` column, for the teacher forward.

    Rows without ``teacher_prompt`` pass through unchanged (a hard error with
    ``require_teacher_prompt=True``). The SAME response tokens are re-encoded; student identity
    and response ids are kept and the policy's trajectories are never touched. ``stash=True``
    publishes the encoded rows one by one as references.
    """

    def __init__(self, *, template: Any):
        self.template = template

    @remote_function(dispatch='all', collect='first', lazy_collect=True, stash=True)
    def __call__(self,
                 trajs: List[Trajectory],
                 *,
                 require_teacher_prompt: bool = False,
                 **kwargs) -> List[Dict[str, Any]]:
        features = []
        for traj in trajs:
            teacher_prompt = ground_truth(traj, 'teacher_prompt') or traj.get('teacher_prompt')
            teacher_images = ground_truth(traj, 'teacher_images')
            if teacher_images is None:
                teacher_images = traj.get('teacher_images')
            if not teacher_prompt and teacher_images is None:
                if require_teacher_prompt:
                    raise ValueError('OPSD requires a per-sample `teacher_prompt` carrying the privileged '
                                     'context; a row in this batch has none.')
                features.append(traj)
                continue
            extra = dict(traj)
            if teacher_images is not None:
                extra['images'] = teacher_images
            # On-policy rows declare their sampled ids; off-policy rows carry them in labels at
            # the same response positions used by model output projection.
            response_ids = traj.get('response_token_ids')
            if response_ids is None:
                labels = traj.get('labels')
                if labels is None:
                    raise ValueError('a privileged teacher view needs response_token_ids or labelled '
                                     'response tokens to re-score.')
                response_ids = [labels[pos] for pos in response_positions(traj)]
            response_ids = [int(t) for t in response_ids]
            messages = list(traj.get('messages') or [])
            assistant = [i for i, message in enumerate(messages) if message.get('role') == 'assistant']
            if len(assistant) == 1:
                feature = encode_privileged_feature(self.template, messages[:assistant[0]], teacher_prompt,
                                                    response_ids, extra)
            else:
                pinned = [dict(message) for message in messages]
                for message in pinned:
                    if message.get('role') == 'user':
                        if teacher_prompt is not None:
                            message['content'] = teacher_prompt
                        break
                else:
                    raise ValueError('teacher_prompt requires a user turn in the prompt to carry the '
                                     'privileged context.')
                feature = encode_privileged_view(self.template, _messages_with_token_ids(pinned, response_ids, traj),
                                                 response_ids, extra)
            for key in _PRIVILEGED_KEYS:
                if key in traj:
                    feature[key] = traj[key]
            features.append(feature)
        return features

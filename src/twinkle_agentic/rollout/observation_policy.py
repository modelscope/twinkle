# Copyright (c) ModelScope Contributors. All rights reserved.
"""Slot-budgeted arrival-side folding of tool observations for long-horizon rollouts.

``ObservationBudgetPolicy`` shrinks oversized tool observations to a token slot *before*
they enter the rollout ledger.  Because the model generates subsequent turns from the
folded context and training forward consumes the exact same ledger tokens, arrival-side
folding never rewrites history: every supervised assistant token keeps its exact sampling
prefix and log-probabilities, and ``GRPOAdvantage`` / ``GRPOLoss`` need no changes.

The policy object is immutable and stateless, so one instance shared across concurrent
episodes (``MultiTurnRollout(concurrency=...)``) is thread-safe.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

# Patterns that carry task-critical state in generic tool observations.
_SALIENCE_PATTERNS = (
    re.compile(r'(?:error|exception|traceback|fail(?:ed|ure)?|timeout|denied|invalid|abort)', re.I),
    re.compile(r'(?:critical|anomaly|review|constraint|policy|rule|forbid|prohibit|limit|threshold)', re.I),
    re.compile(r'(?:binding|key|id|uuid|hash|token|amount|adjust|balance|price|required|expected|target|status)', re.I),
)
_HEX_RE = re.compile(r'\b[0-9a-fA-F]{8,}\b')
_UUID_RE = re.compile(r'\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b')
_NUM_RE = re.compile(r'\b\d{4,}(?:\.\d+)?\b|\b\d+\.\d+\b')
_TS_RE = re.compile(r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?')
_DIGIT_RUN_RE = re.compile(r'\d+')
_WORD_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]{3,}|[一-鿿]{2,}')
_STOPWORDS = frozenset({
    'that',
    'this',
    'with',
    'from',
    'have',
    'will',
    'next',
    'need',
    'must',
    'call',
    'tool',
    'function',
    'arguments',
    'name',
    'type',
    'json',
    'true',
    'false',
    'null',
    'return',
    'result',
    'response',
    'role',
    'content',
    'check',
    'inspect',
    'look',
    'carefully',
    'step',
    'should',
})

# Internal water-filling floor and smooth exponential speed-decay rate (not public knobs).
_MIN_OBS_TOKENS = 120
_SPEED_DECAY = 0.08


@dataclass(frozen=True)
class ObservationBudgetPolicy:
    """Stateless budget policy for tool observation strings before ledger insertion.

    Args:
        max_obs_tokens: Base per-observation slot budget (tokens) at the start of an
            episode. During rollouts with a known context budget, slot budgets follow
            a smooth exponential schedule over completed turns (without hard on/off
            switches) so context growth stays steady and format shock is avoided.
        pinned_keys: Optional domain keywords or field names (case-insensitive) that receive
            top salience priority during folding.  Not required for generic operation.
    """

    max_obs_tokens: int = 1200
    pinned_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.max_obs_tokens < 1:
            raise ValueError(f'max_obs_tokens must be >= 1, got {self.max_obs_tokens}')

    def prepare_observations(
        self,
        observations: Sequence[str],
        *,
        tokenizer: Any,
        current_tokens: int,
        max_tokens: Optional[int] = None,
        turns_completed: int = 0,
        max_turns: int = 6,
        turn_budget: int = 1024,
        context_hint: str = '',
    ) -> list[str]:
        """Fold oversized observations into their allocated token slots.

        Never mutates ``observations`` and never drops a call's position: the returned list
        has exactly the same length and order as ``observations``.  With a known context
        budget, each observation gets a smooth decaying slot capped by remaining physical
        room; if ``max_tokens`` is ``None`` (no context budget known), slots cap at
        ``max_obs_tokens``.
        """
        obs_list = [str(o or '') for o in observations]
        n = len(obs_list)
        if n == 0 or tokenizer is None:
            return obs_list
        lengths = [_token_len(tokenizer, s) for s in obs_list]

        if max_tokens is not None and max_tokens > 0:
            # Smooth exponential variable-speed schedule: slot budgets decay gently with
            # completed turns, keeping context growth and observation format continuous
            # instead of switching abruptly between verbatim pass-through and heavy cuts.
            speed_ratio = math.exp(-_SPEED_DECAY * int(turns_completed))
            soft_cap = max(_MIN_OBS_TOKENS, int(self.max_obs_tokens * speed_ratio))
            bridge_overhead = 48 * n
            physical_room_total = max(0,
                                      int(max_tokens) - int(current_tokens) - int(turn_budget) - 256 - bridge_overhead)
            target_total = sum(min(length, soft_cap) for length in lengths)
            total_slot_tokens = min(target_total, physical_room_total)
            slots = _allocate_slots(lengths, total_slot_tokens, floor=_MIN_OBS_TOKENS, cap=soft_cap)
        else:
            slots = [min(lengths[i], self.max_obs_tokens) for i in range(n)]

        out: list[str] = []
        for i, text in enumerate(obs_list):
            if lengths[i] <= slots[i]:
                out.append(text)
            else:
                out.append(
                    _fold_text(text, slots[i], tokenizer, pinned_keys=self.pinned_keys, context_hint=context_hint))
        return out


def _token_len(tokenizer: Any, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def _allocate_slots(lengths: Sequence[int], total: int, *, floor: int, cap: int) -> list[int]:
    """Deterministic water-filling allocation with floors and per-item caps.

    Short observations donate unused budget to longer ones in the same turn.  The returned
    slots never sum above ``total`` and each slot lies in ``[0, lengths[i]]``.
    """
    n = len(lengths)
    if n == 0 or total <= 0:
        return [0] * n
    caps = [min(max(0, int(L)), max(0, cap)) for L in lengths]
    base = min(max(0, floor), total // n)
    slots = [min(caps[i], base) for i in range(n)]
    rem = total - sum(slots)
    active = [i for i in range(n) if slots[i] < caps[i]]
    while rem > 0 and active:
        share = rem // len(active)
        if share <= 0:
            for i in active[:rem]:
                slots[i] += 1
            rem = 0
            break
        used = 0
        still_active = []
        for i in active:
            room = caps[i] - slots[i]
            give = min(room, share)
            if give < room:
                still_active.append(i)
            slots[i] += give
            used += give
        rem -= used
        if used == 0:
            break
        active = still_active
    return slots


def _line_signature(line: str) -> str:
    s = _TS_RE.sub('<ts>', line)
    s = _UUID_RE.sub('<uuid>', s)
    s = _HEX_RE.sub('<hex>', s)
    s = _DIGIT_RUN_RE.sub('<n>', s)
    return re.sub(r'\s+', ' ', s).strip()[:120]


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def _extract_json_pieces(text: str) -> Optional[list[str]]:
    """Flatten JSON into self-describing entry pieces so individual records can be selected.

    Large arrays (e.g. ``{"transactions": [...90 rows...]}``) must NOT be returned as one
    indivisible blob, otherwise a tight token slot would skip the whole array and drop every
    buried record.  Dict rows carry their own keys so each entry is readable standalone.
    """
    stripped = text.strip()
    if not stripped or stripped[0] not in '{[':
        return None
    try:
        obj = json.loads(stripped)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, (dict, list)):
        return [stripped]

    pieces: list[str] = []

    def emit(obj_part: Any, label: str = '') -> None:
        compact = _compact_json(obj_part)
        if len(compact) <= 380:
            pieces.append(compact if not label else f'{label}: {compact}')
            return
        if isinstance(obj_part, list):
            for idx, item in enumerate(obj_part):
                emit(item, label)
        elif isinstance(obj_part, dict):
            # Group small scalar fields together; emit nested structures separately.
            scalars: dict[str, Any] = {}
            for k, v in obj_part.items():
                if isinstance(v, (dict, list)):
                    if scalars:
                        pieces.append(f'{label} ({k}): {_compact_json(scalars)}' if label else _compact_json(scalars))
                        scalars = {}
                    emit(v, f'{label}.{k}' if label else k)
                else:
                    scalars[k] = v
            if scalars:
                pieces.append(_compact_json(scalars))
        else:
            for chunk_start in range(0, len(compact), 350):
                pieces.append(compact[chunk_start:chunk_start + 350])

    emit(obj)
    return pieces or [stripped]


def _extract_jsonl_pieces(lines: Sequence[str]) -> Optional[list[str]]:
    """Treat multi-line JSONL output as independent row entries when most lines parse."""
    non_empty = [line.strip() for line in lines if line.strip()]
    if len(non_empty) < 3:
        return None
    parsed: list[Optional[Any]] = []
    ok_count = 0
    for line in non_empty:
        if line[:1] not in '{[':
            parsed.append(None)
            continue
        try:
            parsed.append(json.loads(line))
            ok_count += 1
        except ValueError:
            parsed.append(None)
    if ok_count < max(3, int(len(non_empty) * 0.6)):
        return None
    pieces = []
    for line, obj in zip(non_empty, parsed):
        pieces.append(json.dumps(obj, ensure_ascii=False, separators=(',', ':')) if obj is not None else line)
    return pieces


def _extract_pieces(text: str, *, max_piece_chars: int = 700) -> list[tuple[str, int]]:
    """Return ``(piece_text, original_order)`` entries preserving source order indices."""
    stripped = text.strip()
    if not stripped:
        return [('', 0)] if text else []

    json_pieces = _extract_json_pieces(text)
    if json_pieces is not None and len(json_pieces) > 1:
        return [(p, i) for i, p in enumerate(json_pieces) if p]

    raw_lines = text.splitlines()
    jsonl_pieces = _extract_jsonl_pieces(raw_lines)
    if jsonl_pieces is not None:
        return [(p, i) for i, p in enumerate(jsonl_pieces) if p]

    # Plain text / logs / tables: split long physical lines into chunks, then collapse
    # repeated normalized templates (e.g. 80 near-identical heartbeat log lines).
    chunks: list[str] = []
    for line in raw_lines:
        line_s = line.strip()
        if not line_s:
            continue
        if len(line_s) <= max_piece_chars:
            chunks.append(line_s)
        else:
            start = 0
            while start < len(line_s):
                end = min(len(line_s), start + max_piece_chars)
                if end < len(line_s):
                    # Prefer cutting at a comma/space boundary near the target width.
                    window = line_s[max(start, end - 120):end]
                    cut_rel = max(window.rfind(','), window.rfind(' '))
                    if cut_rel > 0:
                        end = max(start, end - 120) + cut_rel + 1
                piece = line_s[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end <= start:
                    end = start + max_piece_chars
                start = end
    if not chunks:
        return [(stripped, 0)]

    groups: dict[str, list[tuple[str, int]]] = {}
    order_keys: list[str] = []
    for idx, chunk in enumerate(chunks):
        sig = _line_signature(chunk)
        if sig not in groups:
            groups[sig] = []
            order_keys.append(sig)
        groups[sig].append((chunk, idx))

    ordered: list[tuple[str, int]] = []
    for sig in order_keys:
        items = groups[sig]
        for chunk, idx in items[:2]:
            ordered.append((chunk, idx))
        extra = len(items) - 2
        if extra > 0:
            sample = items[0][0]
            preview = sample if len(sample) <= 140 else sample[:137] + '...'
            ordered.append((f'[... {extra} similar lines omitted: e.g. {preview}]', items[1][1]))
    ordered.sort(key=lambda pair: pair[1])
    return ordered


def _score_piece(piece: str, *, pinned_lower: Sequence[str], hint_terms: Sequence[str]) -> float:
    if not piece:
        return -1.0
    low = piece.lower()
    score = 1.0
    for key in pinned_lower:
        if key and key in low:
            score += 20.0
    for pat in _SALIENCE_PATTERNS:
        matches = pat.findall(low)
        if matches:
            score += min(len(matches), 3) * 2.5
    score += min(len(set(_HEX_RE.findall(piece))), 4) * 2.0
    score += min(len(set(_UUID_RE.findall(piece))), 2) * 4.0
    score += min(len(set(_NUM_RE.findall(piece))), 6) * 1.0
    for term in hint_terms:
        if term in low:
            score += 5.0
    # Compact score bonus: high information density per token.
    if piece.startswith('[... ') and 'similar lines omitted' in piece:
        score = min(score, 1.5)
    density_bonus = min(3.0, len(_WORD_RE.findall(piece)) / max(12, len(piece) / 12.0))
    score += density_bonus * 0.3
    return score


def _hint_terms(context_hint: str, limit: int = 12) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for word in _WORD_RE.findall(context_hint or ''):
        low = word.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        out.append(low)
        if len(out) >= limit:
            break
    return out


def _hard_truncate_tokens(text: str, budget: int, tokenizer: Any) -> str:
    """Deterministic longest prefix of ``text`` whose exact encoded length is <= budget."""
    if budget <= 0 or not text:
        return ''
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= budget:
        return text
    # Binary search on character prefix length using exact token counts (handles BPE merges).
    lo, hi = 0, min(len(text), max(64, budget * 16))
    best = ''
    best_len = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid]
        n = len(tokenizer.encode(cand, add_special_tokens=False))
        if n <= budget:
            best, best_len = cand, n
            lo = mid + 1
        else:
            hi = mid - 1
    # Extend character-by-character from binary search upper bound (small bounded sweep).
    idx = len(best)
    while best_len < budget and idx < len(text):
        idx += 1
        cand = text[:idx]
        n = len(tokenizer.encode(cand, add_special_tokens=False))
        if n <= budget:
            best, best_len = cand, n
        else:
            break
    return best.rstrip()


def _fold_text(
        text: str,
        budget_tokens: int,
        tokenizer: Any,
        *,
        pinned_keys: Sequence[str] = (),
        context_hint: str = '',
) -> str:
    """Compress one observation string into at most ``budget_tokens`` tokens."""
    if budget_tokens <= 0:
        return ''
    if _token_len(tokenizer, text) <= budget_tokens:
        return text
    if budget_tokens < 20:
        for tag in ('[folded]', '[...]', '..'):
            if _token_len(tokenizer, tag) <= budget_tokens:
                return tag

    budget = int(budget_tokens)
    pieces = _extract_pieces(text)
    if len(pieces) <= 1 and not pieces[0][0]:
        return _hard_truncate_tokens(text, budget, tokenizer)

    pinned_lower = [str(k).lower() for k in pinned_keys if str(k).strip()]
    hint = _hint_terms(context_hint)

    header_full = f'\n[folded: {len(pieces)} parts]'
    header_short = '\n[folded]'
    header = header_full if _token_len(tokenizer, header_full) <= max(16, budget // 8) else header_short
    if _token_len(tokenizer, header) >= budget:
        return _hard_truncate_tokens(text, budget, tokenizer)

    # Rank entries: (efficiency, score, piece, original_order, piece_token_len)
    ranked: list[tuple[float, float, str, int, int]] = []
    for order, (piece, _src_idx) in enumerate(pieces):
        n_tok = _token_len(tokenizer, piece)
        score = _score_piece(piece, pinned_lower=pinned_lower, hint_terms=hint)
        efficiency = score / max(8.0, float(n_tok))**0.35
        ranked.append((efficiency, score, piece, order, n_tok))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

    chosen: list[tuple[int, str]] = []
    approx_tokens = 0
    token_limit = budget - _token_len(tokenizer, header)
    for _eff, _score, piece, order, n_tok in ranked:
        if approx_tokens + n_tok <= token_limit:
            chosen.append((order, piece))
            approx_tokens += n_tok

    # Preserve the leading Error: line for failed tool outputs (is_error_observation contract).
    is_error_input = text.strip().startswith('Error:')
    eff_by_order = {item[3]: (item[0], item[1]) for item in ranked}

    # Try compact header first, then bare body; both verified by exact token count.
    for use_header in (True, False):
        cur = list(chosen)
        while True:
            display = cur
            if is_error_input:
                display = sorted(cur, key=lambda pair: 0 if pair[0] == 0 else 1)
            body = '\n'.join(p for _o, p in display)
            candidate = ((body + header) if (use_header and body) else body).strip()
            if not candidate or _token_len(tokenizer, candidate) <= budget:
                if candidate:
                    return candidate
                break
            # Remove the lowest-priority chosen piece (keep leading Error piece unless last).
            pool = [pair for pair in cur if not (is_error_input and pair[0] == 0)] or cur
            worst = min(pool, key=lambda pair: eff_by_order.get(pair[0], (0.0, 0.0)))[0]
            cur = [pair for pair in cur if pair[0] != worst]

    result = _hard_truncate_tokens(text, budget, tokenizer)
    if not result and budget >= 4:
        # Tiny fallback: keep just the minimal header if it fits.
        tag = '[..]'
        if _token_len(tokenizer, tag) <= budget:
            return tag
    return result[:0]


__all__ = ['ObservationBudgetPolicy']

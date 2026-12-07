# Copyright (c) ModelScope Contributors. All rights reserved.
import re
from typing import Any, Dict, List, Tuple

from .base import ToolCallParser

_VCP_OPEN = '<<<[TOOL_REQUEST]>>>'
_VCP_CLOSE = '<<<[END_TOOL_REQUEST]>>>'

_VCP_BLOCK_RE = re.compile(
    r'<<<\[TOOL_REQUEST\]>>>(.*?)<<<\[END_TOOL_REQUEST\]>>>',
    re.DOTALL,
)

# The ESCAPE delimiters in _VCP_KV_RE pair strictly (a bare plain close delimiter inside does not close
# it); the value cannot carry the outer END marker -- the block regex ends at the first END before KV parsing.
_VCP_KV_RE = re.compile(
    r'(?P<key>[A-Za-z_]\w*)\s*:\s*'
    r'(?:「始ESCAPE」(?P<val_esc>.*?)「末ESCAPE」'
    r'|「始」(?P<val>.*?)「末」)',
    re.DOTALL,
)


class VCPParser(ToolCallParser):
    """VCPChat / VCPSystem tool-call format: ``<<<[TOOL_REQUEST]>>> ... <<<[END_TOOL_REQUEST]>>>``
    wraps one call; parameter values are wrapped in the CJK-bracket delimiters of ``_VCP_KV_RE``
    (plus a strict ESCAPE variant); the function name lives in the ``tool_name`` field."""

    name = 'vcp'
    open_marker = _VCP_OPEN
    close_marker = _VCP_CLOSE

    def detect(self, text: str) -> bool:
        return _VCP_OPEN in (text or '')

    def parse(self, text: str) -> List[Dict[str, Any]]:
        return self._scan(text)[0]

    def parse_errors(self, text: str) -> List[str]:
        return self._scan(text)[1]

    def _scan(self, text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Calls and failures from one pass, so the two cannot disagree."""
        calls: List[Dict[str, Any]] = []
        errors: List[str] = []
        for block in _VCP_BLOCK_RE.findall(text or ''):
            args: Dict[str, Any] = {}
            name = ''
            for m in _VCP_KV_RE.finditer(block):
                k = m.group('key')
                v = m.group('val_esc') if m.group('val_esc') is not None else m.group('val')
                if k == 'tool_name':
                    name = (v or '').strip()
                else:
                    args[k] = v
            if not name:
                errors.append('the block has no "tool_name:" line, '
                              'so there is no tool to call')
                continue
            calls.append({
                'type': 'function',
                'function': {
                    'name': name,
                    'arguments': args,
                },
            })
        return calls, errors

    def clean(self, text: str) -> str:
        return _VCP_BLOCK_RE.sub('', text or '').rstrip()

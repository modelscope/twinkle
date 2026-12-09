# Copyright (c) ModelScope Contributors. All rights reserved.
"""SSRF-safe media fetching and a local-path allowlist.

``safe_http_get`` rejects non-public targets and re-validates every redirect hop;
``checked_media_path`` gates local reads on ``SWIFT_MEDIA_ALLOWED_DIRS`` (comma- or
colon-separated, unset means unrestricted). Both raise ``ValueError`` naming the refused target.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests

#: Allowlist variable, shared with legacy swift's ``SafeMediaPath`` for one ops contract.
MEDIA_ALLOWED_DIRS_ENV = 'SWIFT_MEDIA_ALLOWED_DIRS'

#: Manual redirect cap: each hop is re-validated, so this bounds the loop, not the risk.
_MAX_REDIRECTS = 5

#: Response body cap in MB, read from the same variable as legacy swift's ``SafeUrlFetcher`` (``0`` disables it).
MAX_DOWNLOAD_SIZE_MB_ENV = 'SWIFT_MAX_DOWNLOAD_SIZE_MB'
_DEFAULT_MAX_DOWNLOAD_SIZE_MB = 1024
_CHUNK_SIZE = 1024 * 1024


def _assert_public_host(host: str) -> None:
    """Refuse hosts whose ANY resolved address is non-public, closing the DNS-rebinding window."""
    try:
        addrinfos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f'refusing to fetch media from {host!r}: cannot resolve host ({exc}).') from exc
    if not addrinfos:
        raise ValueError(f'refusing to fetch media from {host!r}: host resolves to no address.')
    for addrinfo in addrinfos:
        address = ipaddress.ip_address(addrinfo[4][0])
        if (address.is_private or address.is_loopback or address.is_link_local or address.is_reserved
                or address.is_multicast or address.is_unspecified):
            raise ValueError(f'refusing to fetch media from {host!r}: resolves to non-public address {address}.')


def _validated_url(url: str) -> str:
    """Return ``url`` as requests will connect to it, or raise when it is not a public http(s) target."""
    if '\\' in url or any(ord(char) < 32 or ord(char) == 127 for char in url):
        raise ValueError(f'refusing to fetch {url!r}: ambiguous URL characters are not allowed.')
    # urllib.parse and requests can disagree about the authority (a backslash before `@` moves the
    # real host), so the address check runs on requests' own normalization.
    prepared = requests.Request('GET', url).prepare().url
    parsed = urlparse(prepared)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError(f'unsupported media URL: {url!r}.')
    _assert_public_host(parsed.hostname)
    return prepared


def _read_capped(response: requests.Response) -> None:
    """Load a streamed body into ``response.content`` so a remote URL cannot exhaust memory."""
    try:
        size_mb = float(os.environ.get(MAX_DOWNLOAD_SIZE_MB_ENV, _DEFAULT_MAX_DOWNLOAD_SIZE_MB) or 0)
    except ValueError:
        size_mb = float(_DEFAULT_MAX_DOWNLOAD_SIZE_MB)
    chunks, size = [], 0
    for chunk in response.iter_content(_CHUNK_SIZE):
        size += len(chunk)
        if size_mb and size > size_mb * 1024 * 1024:
            raise ValueError(f'media download from {response.url!r} exceeds {size_mb:g}MB; raise '
                             f'`{MAX_DOWNLOAD_SIZE_MB_ENV}` (`0` disables the cap).')
        chunks.append(chunk)
    response._content = b''.join(chunks)


def safe_http_get(url: str, *, timeout: float = 30.0, session: Optional[requests.Session] = None) -> requests.Response:
    """GET a public http(s) URL, validating the target address at every redirect hop.

    A caller-supplied ``session`` keeps its retry policy and pool; redirects are followed here
    so each hop is validated. Raises ``ValueError`` for a refused target or too many redirects;
    HTTP errors raise via ``raise_for_status``; the body is capped by ``SWIFT_MAX_DOWNLOAD_SIZE_MB``.
    """
    own_session = session is None
    if own_session:
        session = requests.Session()
    try:
        current = url
        for _hop in range(_MAX_REDIRECTS + 1):
            current = _validated_url(current)
            response = session.get(current, timeout=timeout, allow_redirects=False, stream=True)
            if response.is_redirect:
                location = response.headers.get('Location')
                if not location:
                    raise ValueError(f'media URL redirected without a Location header: {current!r}.')
                response.close()
                current = urljoin(current, location)
                continue
            response.raise_for_status()
            _read_capped(response)
            return response
        raise ValueError(f'media URL exceeded {_MAX_REDIRECTS} redirects: {url!r}.')
    finally:
        if own_session:
            session.close()


def checked_media_path(path: str) -> str:
    """Return ``path`` unchanged when inside the ``SWIFT_MEDIA_ALLOWED_DIRS`` allowlist (unset = unrestricted).

    Paths are resolved through ``realpath`` first, so symlinks and ``..`` cannot escape an
    allowed directory. Directories are separated by commas or colons, the two forms legacy
    swift and this module each accepted before they shared the variable.
    """
    allowed = os.environ.get(MEDIA_ALLOWED_DIRS_ENV, '').strip()
    if not allowed:
        return path
    real_path = os.path.realpath(path)
    for root in filter(None, (item.strip() for item in re.split(rf'[,{re.escape(os.pathsep)}]', allowed))):
        root = os.path.realpath(os.path.expanduser(root))
        if os.path.commonpath([real_path, root]) == root:
            return path
    raise ValueError(f'refusing to read media path {path!r}: outside {MEDIA_ALLOWED_DIRS_ENV} allowlist.')

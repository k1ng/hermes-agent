"""Read-only credential_pool lookups for provider model discovery.

A provider key added through ``hermes auth`` / the desktop credential pool lives in
``auth.json`` and is never exported into the process environment. Model discovery
(``/v1/models`` probes behind the ``/model`` picker) must still see it: a restricted
key — e.g. a Vercel AI Gateway Token Pass key, whose ``/v1/models`` answers with only
the subscription's featured models — otherwise falls back to the static catalog.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

logger = logging.getLogger(__name__)


def _stored_rows(provider: str) -> list[dict[str, Any]]:
    from hermes_cli.auth import read_credential_pool

    try:
        return [row for row in read_credential_pool(provider) if isinstance(row, dict)]
    except Exception:  # health: allow BLE001 -- a corrupt auth store must not break the picker; logged
        logger.warning("credential_pool read for %s model discovery failed", provider)
        return []


def _catalog_candidates(provider: str) -> list[PooledCredential]:
    from agent.credential_pool import AUTH_TYPE_API_KEY, PooledCredential
    from agent.credential_pool_selection import eligible_pool_entries
    from hermes_cli.auth import has_usable_secret

    entries = []
    explicit_api_keys = set()
    for row in _stored_rows(provider):
        try:
            entry = PooledCredential.from_dict(provider, row)
        except (ValueError, OverflowError, OSError):
            continue  # a corrupt timestamp must not hide sibling credentials
        if (not isinstance(entry.access_token, (str, type(None)))
                or not isinstance(entry.last_status_at, (int, float, type(None)))
                or not isinstance(entry.model_cooldowns, (dict, type(None)))
                or not isinstance(entry.model_cooldown_kinds, (dict, type(None)))
                or any(not isinstance(kind, str) for kind in (entry.model_cooldown_kinds or {}).values())):
            continue
        entries.append(entry)
        if row.get("auth_type") == AUTH_TYPE_API_KEY and entry.auth_type == AUTH_TYPE_API_KEY:
            explicit_api_keys.add(id(entry))

    # Cooldown lengths depend on the whole valid pool, even rows we cannot send as API keys.
    candidates = [entry for entry in eligible_pool_entries(entries)
                  if id(entry) in explicit_api_keys and has_usable_secret(entry.runtime_api_key)
                  and type(entry.priority) is int and type(entry.request_count) is int]
    return sorted(candidates, key=lambda entry: entry.priority)


def _runtime_route(entry: PooledCredential) -> tuple[str, str]:
    return entry.runtime_api_key.strip(), str(entry.runtime_base_url or "").strip()


def catalog_pool_identity(provider: str) -> str:
    """Credential identity for hashing only; never log or persist this value in the clear."""
    from agent.credential_pool import STRATEGY_RANDOM
    from agent.credential_pool.providers import get_pool_strategy
    from agent.credential_pool_selection import pick_pool_entry

    strategy = get_pool_strategy(provider)
    candidates = _catalog_candidates(provider)
    if candidates and strategy != STRATEGY_RANDOM:
        candidates = [pick_pool_entry(candidates, strategy)]
    # Under random, fingerprint the eligible routes rather than drawing a different key than the fetch.
    return json.dumps([strategy, [_runtime_route(entry) for entry in candidates]])


def pool_api_key_for_catalog(provider: str, *, prefer_runtime: bool = True) -> tuple[str, str]:
    """Read an API-key row and its own URL without loading or rotating a live pool.

    Use runtime health and strategy rules on the stored snapshot. Callers that need the
    legacy first-stored-key contract (Anthropic discovery and its cache identity) opt out.
    """
    from agent.credential_pool import AUTH_TYPE_API_KEY
    from agent.credential_pool.entries import _normalize_pool_auth_type
    from agent.credential_pool.providers import get_pool_strategy
    from agent.credential_pool_selection import pick_pool_entry

    if prefer_runtime:
        candidates = _catalog_candidates(provider)
        if candidates:
            return _runtime_route(pick_pool_entry(candidates, get_pool_strategy(provider)))
    else:
        for row in _stored_rows(provider):
            raw_key = row.get("access_token")
            if (row.get("auth_type") == AUTH_TYPE_API_KEY
                    and _normalize_pool_auth_type(provider, raw_key, AUTH_TYPE_API_KEY) == AUTH_TYPE_API_KEY
                    and (key := str(raw_key or "").strip())):
                return key, str(row.get("base_url") or row.get("inference_base_url") or "").strip()
    return "", ""


def anthropic_pool_catalog_credentials() -> tuple[str, str]:
    """Keep Anthropic's stable first stored API-key route (never an OAuth token)."""
    return pool_api_key_for_catalog("anthropic", prefer_runtime=False)

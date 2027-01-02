"""Key-scoped model catalog for Vercel AI Gateway subscriptions."""

from collections.abc import Callable
from typing import Any

from hermes_cli.models_credential_pool import pool_api_key_for_catalog
from hermes_constants import AI_GATEWAY_BASE_URL


def fetch_subscription_catalog(
    env: Callable[[str], str], get_json: Callable[..., Any], *, timeout: float, user_agent: Callable[[], str],
) -> list[str] | None:
    api_key = env("AI_GATEWAY_API_KEY")
    if api_key:
        base_url = env("AI_GATEWAY_BASE_URL")
    else:
        # Keep a stored key paired with its runtime endpoint, not an env credential's URL.
        api_key, base_url = pool_api_key_for_catalog("ai-gateway")
    if not api_key:
        return None

    headers = {"Authorization": f"Bearer {api_key}", "User-Agent": user_agent()}
    try:
        url = (base_url or AI_GATEWAY_BASE_URL).rstrip("/") + "/models"
        data = get_json(url, timeout=timeout, headers=headers)
        return [
            m["id"] for m in data.get("data", [])
            if m.get("id") and m.get("type") == "language" and "tool-use" in (m.get("tags") or [])]
    except Exception:  # health: allow BLE001 -- the picker falls back when live discovery fails
        return None
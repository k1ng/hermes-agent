"""AI Gateway model list and pricing translation.

Vercel AI Gateway exposes ``/v1/models`` with a richer shape than OpenAI's
spec (type, tags, pricing). The pricing object uses ``input`` / ``output``
where hermes's shared picker expects ``prompt`` / ``completion``; these tests
pin the translation and the curated-list filtering.
"""
import json
import time
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import pytest

from hermes_constants import get_hermes_home
from hermes_cli import models as models_module
from hermes_cli import models_pricing
from hermes_cli.models import VERCEL_AI_GATEWAY_MODELS, _ai_gateway_model_is_free, fetch_ai_gateway_models
from hermes_cli.models_pricing import fetch_ai_gateway_pricing


def _mock_urlopen(payload):
    """Build a urlopen() context manager mock returning the given payload."""
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode()
    ctx = MagicMock()
    ctx.__enter__.return_value = resp
    ctx.__exit__.return_value = False
    return ctx


def _reset_caches():
    models_module._ai_gateway_catalog_cache = None
    models_pricing._pricing_cache.clear()


def test_ai_gateway_pricing_translates_input_output_to_prompt_completion():
    _reset_caches()
    payload = {
        "data": [
            {
                "id": "moonshotai/kimi-k2.5",
                "type": "language",
                "pricing": {
                    "input": "0.0000006",
                    "output": "0.0000025",
                    "input_cache_read": "0.00000015",
                    "input_cache_write": "0.0000006",
                },
            }
        ]
    }
    with patch("urllib.request.urlopen", return_value=_mock_urlopen(payload)):
        result = fetch_ai_gateway_pricing(force_refresh=True)

    entry = result["moonshotai/kimi-k2.5"]
    assert entry["prompt"] == "0.0000006"
    assert entry["completion"] == "0.0000025"
    assert entry["input_cache_read"] == "0.00000015"
    assert entry["input_cache_write"] == "0.0000006"


def test_ai_gateway_pricing_returns_empty_on_fetch_failure():
    _reset_caches()
    with patch("urllib.request.urlopen", side_effect=OSError("network down")):
        result = fetch_ai_gateway_pricing(force_refresh=True)
    assert result == {}


def test_ai_gateway_pricing_skips_entries_without_pricing_dict():
    _reset_caches()
    payload = {
        "data": [
            {"id": "x/y", "pricing": None},
            {"id": "a/b", "pricing": {"input": "0", "output": "0"}},
        ]
    }
    with patch("urllib.request.urlopen", return_value=_mock_urlopen(payload)):
        result = fetch_ai_gateway_pricing(force_refresh=True)
    assert "x/y" not in result
    assert result["a/b"] == {"prompt": "0", "completion": "0"}


def test_ai_gateway_free_detector():
    assert _ai_gateway_model_is_free({"input": "0", "output": "0"}) is True
    assert _ai_gateway_model_is_free({"input": "0", "output": "0.01"}) is False
    assert _ai_gateway_model_is_free({"input": "0.01", "output": "0"}) is False
    assert _ai_gateway_model_is_free(None) is False
    assert _ai_gateway_model_is_free({"input": "not a number"}) is False


def test_fetch_ai_gateway_models_filters_against_live_catalog():
    _reset_caches()
    preferred = [mid for mid, _ in VERCEL_AI_GATEWAY_MODELS]
    live_ids = preferred[:3]  # only first three exist live
    payload = {
        "data": [
            {"id": mid, "pricing": {"input": "0.001", "output": "0.002"}}
            for mid in live_ids
        ]
    }
    with patch("hermes_cli.models._urlopen_model_catalog_request", return_value=_mock_urlopen(payload)):
        result = fetch_ai_gateway_models(force_refresh=True)

    assert [mid for mid, _ in result] == live_ids
    assert result[0][1] == "recommended"


def test_fetch_ai_gateway_models_tags_free_models():
    _reset_caches()
    first_id = VERCEL_AI_GATEWAY_MODELS[0][0]
    second_id = VERCEL_AI_GATEWAY_MODELS[1][0]
    payload = {
        "data": [
            {"id": first_id, "pricing": {"input": "0.001", "output": "0.002"}},
            {"id": second_id, "pricing": {"input": "0", "output": "0"}},
        ]
    }
    with patch("hermes_cli.models._urlopen_model_catalog_request", return_value=_mock_urlopen(payload)):
        result = fetch_ai_gateway_models(force_refresh=True)

    by_id = dict(result)
    assert by_id[first_id] == "recommended"
    assert by_id[second_id] == "free"


def test_free_moonshot_model_auto_promoted_to_top_even_if_not_curated():
    _reset_caches()
    first_curated = VERCEL_AI_GATEWAY_MODELS[0][0]
    unlisted_free_moonshot = "moonshotai/kimi-coder-free-preview"
    payload = {
        "data": [
            {"id": first_curated, "pricing": {"input": "0.001", "output": "0.002"}},
            {"id": unlisted_free_moonshot, "pricing": {"input": "0", "output": "0"}},
        ]
    }
    with patch("hermes_cli.models._urlopen_model_catalog_request", return_value=_mock_urlopen(payload)):
        result = fetch_ai_gateway_models(force_refresh=True)

    assert result[0] == (unlisted_free_moonshot, "recommended")
    assert any(mid == first_curated for mid, _ in result)


def test_paid_moonshot_does_not_get_auto_promoted():
    _reset_caches()
    first_curated = VERCEL_AI_GATEWAY_MODELS[0][0]
    payload = {
        "data": [
            {"id": first_curated, "pricing": {"input": "0.001", "output": "0.002"}},
            {"id": "moonshotai/some-paid-variant", "pricing": {"input": "0.001", "output": "0.002"}},
        ]
    }
    with patch("hermes_cli.models._urlopen_model_catalog_request", return_value=_mock_urlopen(payload)):
        result = fetch_ai_gateway_models(force_refresh=True)

    assert result[0][0] == first_curated


def test_fetch_ai_gateway_models_falls_back_on_error():
    _reset_caches()
    with patch("hermes_cli.models._urlopen_model_catalog_request", side_effect=OSError("network")):
        result = fetch_ai_gateway_models(force_refresh=True)
    assert result == list(VERCEL_AI_GATEWAY_MODELS)


def test_fetch_ai_gateway_models_uses_credential_pool_when_env_key_unset(monkeypatch):
    """A key stored in the credential pool (e.g. a restricted Token Pass key) still drives the
    picker catalog; without this the env-only read fell back to the 15-model static snapshot."""
    from hermes_cli import auth

    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("AI_GATEWAY_BASE_URL", raising=False)
    monkeypatch.setattr(
        auth, "read_credential_pool",
        lambda provider_id=None: [{"auth_type": "api_key", "access_token": "vck-pool-key",
                                   "base_url": "https://pool.example.test/v1"}]
        if provider_id == "ai-gateway" else [])
    with patch("hermes_cli.models._urlopen_model_catalog_request", return_value=_mock_urlopen({"data": []})) as opener:
        assert models_module._fetch_ai_gateway_models() == []
    req = opener.call_args.args[0]
    assert req.get_header("Authorization") == "Bearer vck-pool-key"
    assert req.full_url == "https://pool.example.test/v1/models"


def test_fetch_ai_gateway_models_env_key_wins_over_credential_pool(monkeypatch):
    from hermes_cli import auth

    monkeypatch.setenv("AI_GATEWAY_API_KEY", "gw-env")
    monkeypatch.delenv("AI_GATEWAY_BASE_URL", raising=False)
    monkeypatch.setattr(
        auth, "read_credential_pool",
        lambda provider_id=None: [{"auth_type": "api_key", "access_token": "pool-token"}])
    with patch("hermes_cli.models._urlopen_model_catalog_request", return_value=_mock_urlopen({"data": []})) as opener:
        assert models_module._fetch_ai_gateway_models() == []
    req = opener.call_args.args[0]
    assert req.get_header("Authorization") == "Bearer gw-env"
    assert req.full_url == "https://ai-gateway.vercel.sh/v1/models"


def test_fetch_ai_gateway_models_no_key_skips_the_catalog_request(monkeypatch):
    """Neither an env key nor a pool entry: no request, static list (unchanged behaviour)."""
    from hermes_cli import auth

    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setattr(auth, "read_credential_pool", lambda provider_id=None: [])
    with patch("hermes_cli.models._urlopen_model_catalog_request") as opener:
        assert models_module._fetch_ai_gateway_models() is None
    assert opener.call_count == 0


def test_fetch_ai_gateway_models_skips_non_api_key_pool_rows(monkeypatch):
    """An OAuth-typed pool row's token is not a Bearer API key: skip it (and use the next
    api_key row when there is one)."""
    from hermes_cli import auth

    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("AI_GATEWAY_BASE_URL", raising=False)
    monkeypatch.setattr(
        auth, "read_credential_pool",
        lambda provider_id=None: [
            {"auth_type": "oauth", "access_token": "oauth-token"},
            {"auth_type": "api_key", "access_token": "vck-pool-key",
             "base_url": "https://pool.example.test/v1"},
        ])
    with patch("hermes_cli.models._urlopen_model_catalog_request", return_value=_mock_urlopen({"data": []})) as opener:
        assert models_module._fetch_ai_gateway_models() == []
    assert opener.call_args.args[0].get_header("Authorization") == "Bearer vck-pool-key"

    monkeypatch.setattr(
        auth, "read_credential_pool",
        lambda provider_id=None: [{"auth_type": "oauth", "access_token": "oauth-token"}])
    with patch("hermes_cli.models._urlopen_model_catalog_request") as opener:
        assert models_module._fetch_ai_gateway_models() is None
    assert opener.call_count == 0


def test_fetch_ai_gateway_models_routes_bearer_through_catalog_opener(monkeypatch):
    """The keyed catalog GET carries the AI Gateway bearer, so it must go through the
    redirect-safe catalog opener rather than bare urlopen (which forwards headers cross-origin)."""
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "gw-secret")
    with patch("hermes_cli.models._urlopen_model_catalog_request", return_value=_mock_urlopen({"data": []})) as opener:
        assert models_module._fetch_ai_gateway_models() == []
    req = opener.call_args.args[0]
    assert req.get_header("Authorization") == "Bearer gw-secret"


@pytest.mark.parametrize("strategy, first_health", [
    pytest.param("round_robin", {"last_status": "dead", "last_status_at": 1}, id="dead-first"),
    pytest.param("least_used", {"request_count": 10}, id="least-used"),
])
def test_ai_gateway_picker_uses_preferred_healthy_pool_key(monkeypatch, strategy, first_health):
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv("AI_GATEWAY_BASE_URL", "https://default.example.test/v1")
    home = get_hermes_home()
    (home / "config.yaml").write_text(f"credential_pool_strategies: {{ai-gateway: {strategy}}}\n")
    store = home / "auth.json"
    store.write_text(json.dumps({"version": 1, "credential_pool": {"ai-gateway": [
        {"id": "first", "auth_type": "api_key", "priority": 0, "access_token": "first-key",
         "base_url": "https://first.example.test/v1", **first_health},
        {"id": "oauth", "auth_type": "oauth", "priority": 1, "access_token": "oauth-token"},
        {"id": "preferred", "auth_type": "api_key", "priority": 2, "access_token": "pass-key",
         "base_url": "https://pass.example.test/v1", "request_count": 1},
        {"id": "backup", "auth_type": "api_key", "priority": 3, "access_token": "backup-key",
         "base_url": "https://backup.example.test/v1", "request_count": 2},
    ]}}))
    before = store.read_bytes()
    subscription_model = "subscription/featured-chat"
    seen = []

    def open_catalog(request, *, timeout):
        route = (request.get_header("Authorization"), request.full_url)
        seen.append(route)
        data = [{"id": subscription_model, "type": "language", "tags": ["tool-use"]}]
        return _mock_urlopen({"data": data if route == expected_route else []})

    expected_route = ("Bearer pass-key", "https://pass.example.test/v1/models")
    monkeypatch.setattr(models_module, "_urlopen_model_catalog_request", open_catalog)

    assert models_module.provider_model_ids("ai-gateway") == [subscription_model], seen
    assert models_module.provider_model_ids("ai-gateway") == [subscription_model]
    assert seen == [expected_route, expected_route]
    assert store.read_bytes() == before


def _stored_gateway_keys(monkeypatch, rows, *, strategy="fill_first"):
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("AI_GATEWAY_BASE_URL", raising=False)
    home = get_hermes_home()
    config = home / "config.yaml"
    config.write_text(f"credential_pool_strategies: {{ai-gateway: {strategy}}}\n")
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"ai-gateway": [
        {"auth_type": "api_key", "id": str(index), "priority": index, **row}
        for index, row in enumerate(rows)
    ]}}))
    return config


def _model_catalog_for_keys(monkeypatch, models_by_key):
    requests = []

    def open_catalog(request, *, timeout):
        authorization = request.get_header("Authorization")
        requests.append((authorization, request.full_url))
        model = models_by_key[authorization]
        return _mock_urlopen({"data": [{"id": model, "type": "language", "tags": ["tool-use"]}]})

    monkeypatch.setattr(models_module, "_urlopen_model_catalog_request", open_catalog)
    return requests


def test_gateway_pool_key_ignores_unused_inference_url(monkeypatch):
    _stored_gateway_keys(monkeypatch, [{"access_token": "pass-key",
                                      "inference_base_url": "https://unrelated.example.test/v1"}])
    monkeypatch.setenv("AI_GATEWAY_BASE_URL", "https://env-only.example.test/v1")
    requests = _model_catalog_for_keys(monkeypatch, {"Bearer pass-key": "subscription/chat"})

    assert models_module.provider_model_ids("ai-gateway") == ["subscription/chat"]
    assert requests == [("Bearer pass-key", "https://ai-gateway.vercel.sh/v1/models")]


@pytest.mark.parametrize("bad_fields", [{"priority": None}, {"request_count": "0"}])
def test_gateway_malformed_pool_row_does_not_hide_valid_key(monkeypatch, bad_fields):
    _stored_gateway_keys(monkeypatch, [
        {"access_token": "malformed-key", **bad_fields},
        {"access_token": "valid-key", "request_count": 0},
    ], strategy="least_used")
    requests = _model_catalog_for_keys(monkeypatch, {"Bearer valid-key": "subscription/chat"})

    assert models_module.provider_model_ids("ai-gateway") == ["subscription/chat"]
    assert [auth for auth, _ in requests] == ["Bearer valid-key"]


def test_cached_gateway_picker_refreshes_when_pool_strategy_changes(monkeypatch):
    config = _stored_gateway_keys(monkeypatch, [
        {"access_token": "first-key", "request_count": 9},
        {"access_token": "least-used-key", "request_count": 0},
    ])
    requests = _model_catalog_for_keys(monkeypatch, {
        "Bearer first-key": "subscription/first", "Bearer least-used-key": "subscription/second",
    })

    assert models_module.cached_provider_model_ids("ai-gateway") == ["subscription/first"]
    assert models_module.cached_provider_model_ids("ai-gateway") == ["subscription/first"]
    assert len(requests) == 1

    config.write_text("credential_pool_strategies: {ai-gateway: least_used}\n")

    assert models_module.cached_provider_model_ids("ai-gateway") == ["subscription/second"]
    assert [auth for auth, _ in requests] == ["Bearer first-key", "Bearer least-used-key"]


def test_gateway_keyless_sibling_does_not_shorten_pool_cooldown(monkeypatch):
    _stored_gateway_keys(monkeypatch, [
        {"access_token": "cooling-key", "last_status": "exhausted", "last_error_code": 429,
         "last_status_at": time.time() - 120},
        {"access_token": ""},
    ])
    requests = _model_catalog_for_keys(monkeypatch, {"Bearer cooling-key": "subscription/chat"})

    assert models_module._fetch_ai_gateway_models() is None
    assert requests == []


@pytest.mark.parametrize("untyped", ["missing", None])
def test_gateway_pool_requires_explicit_api_key_type(monkeypatch, untyped):
    from hermes_cli import auth

    rows = [{"access_token": "not-an-api-key"}, {"auth_type": "api_key", "access_token": "valid-key"}]
    if untyped != "missing":
        rows[0]["auth_type"] = untyped
    monkeypatch.setattr(auth, "read_credential_pool", lambda provider: rows)
    requests = _model_catalog_for_keys(monkeypatch, {"Bearer valid-key": "subscription/chat"})

    assert models_module.provider_model_ids("ai-gateway") == ["subscription/chat"]
    assert [key for key, _ in requests] == ["Bearer valid-key"]


@pytest.mark.parametrize("health", [
    {"last_status": "exhausted", "last_status_at": {"bad": 1}},
    {"model_cooldowns": [1]},
])
def test_gateway_bad_health_data_does_not_hide_healthy_sibling(monkeypatch, health):
    _stored_gateway_keys(monkeypatch, [
        {"access_token": "bad-health-key", **health}, {"access_token": "valid-key"},
    ])
    requests = _model_catalog_for_keys(monkeypatch, {"Bearer valid-key": "subscription/chat"})

    assert models_module.provider_model_ids("ai-gateway") == ["subscription/chat"]
    assert [key for key, _ in requests] == ["Bearer valid-key"]


def test_cached_gateway_picker_refreshes_when_preferred_key_cooldown_expires(monkeypatch):
    from agent import credential_pool_selection

    clock = SimpleNamespace(now=time.time())
    monkeypatch.setattr(credential_pool_selection, "time", SimpleNamespace(time=lambda: clock.now))
    _stored_gateway_keys(monkeypatch, [
        {"access_token": "preferred-key", "last_status": "exhausted", "last_error_reset_at": clock.now + 60},
        {"access_token": "backup-key"},
    ])
    requests = _model_catalog_for_keys(monkeypatch, {
        "Bearer preferred-key": "subscription/preferred", "Bearer backup-key": "subscription/backup",
    })
    store = get_hermes_home() / "auth.json"
    original = store.read_bytes()

    assert models_module.cached_provider_model_ids("ai-gateway") == ["subscription/backup"]
    assert models_module.cached_provider_model_ids("ai-gateway") == ["subscription/backup"]
    assert len(requests) == 1
    clock.now += 61

    assert models_module.cached_provider_model_ids("ai-gateway") == ["subscription/preferred"]
    assert [key for key, _ in requests] == ["Bearer backup-key", "Bearer preferred-key"]
    assert store.read_bytes() == original

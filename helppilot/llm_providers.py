"""Universal LLM provider registry, API key format validation, and call wrapper.

Supports:
  - Anthropic   (sk-ant-...)
  - Google      (AIza...)
  - OpenAI      (sk-... / sk-proj-...)
  - Groq        (gsk_...)
  - OpenRouter  (sk-or-v1-...)
  - Grok (xAI)  (xai-...)
  - OpenLLM / Custom OpenAI-Compatible (base URL + optional key)

Keys live only in runtime memory / environment / Streamlit secrets and are NEVER
logged, echoed in plaintext, or mentioned outside the Settings / About tabs.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    env_var: str
    key_format_hint: str
    key_placeholder: str
    key_regex: str
    default_base_url: str
    default_model: str
    fast_model: str
    docs_url: str
    requires_key: bool = True


PROVIDERS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI",
        env_var="OPENAI_API_KEY",
        key_format_hint="Starts with `sk-` or `sk-proj-` (min 20 chars)",
        key_placeholder="sk-proj-...",
        key_regex=r"^sk-[A-Za-z0-9_\-]{16,}$",
        default_base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        fast_model="gpt-4o-mini",
        docs_url="https://platform.openai.com/api-keys",
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        label="Anthropic (Claude)",
        env_var="ANTHROPIC_API_KEY",
        key_format_hint="Starts with `sk-ant-` (e.g. `sk-ant-api03-...`)",
        key_placeholder="sk-ant-api03-...",
        key_regex=r"^sk-ant-[A-Za-z0-9_\-]{16,}$",
        default_base_url="https://api.anthropic.com/v1",
        default_model="claude-3-5-sonnet-latest",
        fast_model="claude-3-5-haiku-latest",
        docs_url="https://console.anthropic.com/settings/keys",
    ),
    "google": ProviderSpec(
        id="google",
        label="Google Gemini",
        env_var="GOOGLE_API_KEY",
        key_format_hint="Starts with `AIza` (39 chars typical)",
        key_placeholder="AIzaSy...",
        key_regex=r"^AIza[A-Za-z0-9_\-]{20,}$",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_model="gemini-2.0-flash",
        fast_model="gemini-2.0-flash-lite",
        docs_url="https://aistudio.google.com/apikey",
    ),
    "groq": ProviderSpec(
        id="groq",
        label="Groq",
        env_var="GROQ_API_KEY",
        key_format_hint="Starts with `gsk_` (min 20 chars)",
        key_placeholder="gsk_...",
        key_regex=r"^gsk_[A-Za-z0-9_\-]{16,}$",
        default_base_url="https://api.groq.com/openai/v1",
        default_model="openai/gpt-oss-120b",
        fast_model="openai/gpt-oss-20b",
        docs_url="https://console.groq.com/keys",
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        label="OpenRouter",
        env_var="OPENROUTER_API_KEY",
        key_format_hint="Starts with `sk-or-v1-` (or `sk-or-`)",
        key_placeholder="sk-or-v1-...",
        key_regex=r"^sk-or-[A-Za-z0-9_\-]{16,}$",
        default_base_url="https://openrouter.ai/api/v1",
        default_model="openai/gpt-4o-mini",
        fast_model="openai/gpt-4o-mini",
        docs_url="https://openrouter.ai/keys",
    ),
    "grok": ProviderSpec(
        id="grok",
        label="Grok (xAI)",
        env_var="XAI_API_KEY",
        key_format_hint="Starts with `xai-` (min 20 chars)",
        key_placeholder="xai-...",
        key_regex=r"^xai-[A-Za-z0-9_\-]{16,}$",
        default_base_url="https://api.x.ai/v1",
        default_model="grok-2-latest",
        fast_model="grok-2-latest",
        docs_url="https://console.x.ai/",
    ),
    "openllm": ProviderSpec(
        id="openllm",
        label="OpenLLM / Custom OpenAI-Compatible",
        env_var="OPENLLM_API_KEY",
        key_format_hint="Optional bearer token (any non-whitespace format) + server base URL (e.g. `http://localhost:3000/v1`)",
        key_placeholder="Optional token or custom key",
        key_regex=r"^\S{0,}$",
        default_base_url="http://localhost:3000/v1",
        default_model="meta-llama/Llama-3.1-8B-Instruct",
        fast_model="meta-llama/Llama-3.1-8B-Instruct",
        docs_url="https://github.com/bentoml/OpenLLM",
        requires_key=False,
    ),
}

PROVIDER_ORDER = ["openai", "anthropic", "google", "groq", "openrouter", "grok", "openllm"]


def detect_provider_from_key(key: str) -> str | None:
    """Best-effort auto-detection of provider from key prefix."""
    k = (key or "").strip()
    if not k:
        return None
    if k.startswith("sk-ant-"):
        return "anthropic"
    if k.startswith("sk-or-"):
        return "openrouter"
    if k.startswith("AIza"):
        return "google"
    if k.startswith("gsk_"):
        return "groq"
    if k.startswith("xai-"):
        return "grok"
    if k.startswith("sk-"):
        return "openai"
    return None


def validate_api_key(provider_id: str, key: str, base_url: str | None = None) -> tuple[bool, str]:
    """Validate API key format (and URL for OpenLLM/custom). Never echoes the key."""
    spec = PROVIDERS.get(provider_id)
    if not spec:
        return False, "Unknown provider selected."

    cleaned = (key or "").strip()
    if provider_id == "openllm":
        url = (base_url or spec.default_base_url).strip()
        if not re.match(r"^https?://\S+", url):
            return False, "Please enter a valid http:// or https:// base URL (e.g. http://localhost:3000/v1)."
        if any(ch.isspace() for ch in cleaned):
            return False, "Token must not contain spaces or newlines."
        return True, "Custom OpenLLM endpoint format looks valid."

    if not cleaned:
        return False, f"Please enter a key matching the {spec.label} format."
    if any(ch.isspace() for ch in cleaned):
        return False, "Value must not contain spaces or line breaks."
    if not re.match(spec.key_regex, cleaned):
        return False, f"Invalid format for {spec.label}. Expected: {spec.key_format_hint.replace('`', '')}"
    return True, f"{spec.label} format verified."


def mask_key(key: str | None) -> str:
    """Return a non-sensitive masked preview showing only the last 4 chars."""
    k = (key or "").strip()
    if not k:
        return "Not configured"
    if len(k) <= 6:
        return "••••"
    return f"••••••{k[-4:]}"


def get_env_key(provider_id: str) -> str:
    spec = PROVIDERS.get(provider_id)
    if not spec:
        return ""
    val = os.getenv(spec.env_var, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        if spec.env_var in st.secrets:
            return str(st.secrets[spec.env_var]).strip()
    except Exception:
        pass
    return ""


def active_runtime_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve active provider config from runtime overrides or environment."""
    overrides = overrides or {}
    provider_id = overrides.get("provider_id")
    api_key = (overrides.get("api_key") or "").strip()
    base_url = (overrides.get("base_url") or "").strip()
    model = (overrides.get("model") or "").strip()

    if not provider_id:
        for pid in PROVIDER_ORDER:
            env_k = get_env_key(pid)
            if env_k:
                provider_id = pid
                api_key = api_key or env_k
                break

    if not provider_id:
        return {"configured": False, "provider_id": None, "api_key": "", "base_url": "", "model": ""}

    spec = PROVIDERS[provider_id]
    final_key = api_key or get_env_key(provider_id)
    final_url = base_url or spec.default_base_url
    final_model = model or spec.default_model
    configured = bool(final_key) or (provider_id == "openllm" and bool(final_url))
    return {
        "configured": configured,
        "provider_id": provider_id,
        "provider_label": spec.label,
        "api_key": final_key,
        "base_url": final_url.rstrip("/"),
        "model": final_model,
        "fast_model": model or spec.fast_model,
    }


def test_connection(provider_id: str, api_key: str, base_url: str = "", model: str = "") -> tuple[bool, str]:
    """Lightweight connectivity probe (short timeout, safe error messages)."""
    spec = PROVIDERS.get(provider_id)
    if not spec:
        return False, "Unsupported provider."
    url = (base_url or spec.default_base_url).rstrip("/")
    key = (api_key or "").strip()
    target_model = (model or spec.fast_model).strip()
    try:
        with httpx.Client(timeout=10.0) as client:
            if provider_id == "anthropic":
                resp = client.post(
                    f"{url}/messages",
                    headers={
                        "x-api-key": key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": target_model,
                        "max_tokens": 8,
                        "messages": [{"role": "user", "content": "ping"}],
                    },
                )
            elif provider_id == "google":
                resp = client.post(
                    f"{url}/models/{target_model}:generateContent",
                    params={"key": key},
                    json={"contents": [{"parts": [{"text": "ping"}]}]},
                )
            else:
                headers = {"content-type": "application/json"}
                if key:
                    headers["Authorization"] = f"Bearer {key}"
                resp = client.post(
                    f"{url}/chat/completions",
                    headers=headers,
                    json={
                        "model": target_model,
                        "max_tokens": 8,
                        "messages": [{"role": "user", "content": "ping"}],
                    },
                )
        if resp.status_code < 300:
            return True, f"Connected to {spec.label} ({target_model})."
        if resp.status_code in (401, 403):
            return False, f"Authentication rejected by {spec.label} (HTTP {resp.status_code}). Check the credential and permissions."
        if resp.status_code == 404:
            return False, f"Model or endpoint not found on {spec.label} (HTTP 404). Verify the model name and base URL."
        return False, f"{spec.label} returned HTTP {resp.status_code}. Please try again."
    except httpx.TimeoutException:
        return False, f"Connection to {spec.label} timed out."
    except Exception:
        return False, f"Could not reach {spec.label}. Check network access or base URL."


def chat_complete(
    messages: list[dict[str, str]],
    cfg: dict[str, Any],
    *,
    use_fast: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> str:
    """Unified chat completion across OpenAI, Anthropic, Google, Groq, OpenRouter, Grok, OpenLLM."""
    provider_id = cfg["provider_id"]
    api_key = cfg.get("api_key", "")
    base_url = cfg["base_url"].rstrip("/")
    model = cfg["fast_model"] if use_fast else cfg["model"]

    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    system_text = "\n\n".join(system_parts)
    convo = [m for m in messages if m["role"] != "system"]

    with httpx.Client(timeout=30.0) as client:
        if provider_id == "anthropic":
            payload: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": m["role"], "content": m["content"]} for m in convo],
            }
            if system_text:
                payload["system"] = system_text
            resp = client.post(
                f"{base_url}/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            blocks = data.get("content", [])
            return "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()

        if provider_id == "google":
            contents = [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": [{"text": m["content"]}],
                }
                for m in convo
            ]
            payload = {
                "contents": contents,
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
            }
            if system_text:
                payload["systemInstruction"] = {"parts": [{"text": system_text}]}
            resp = client.post(
                f"{base_url}/models/{model}:generateContent",
                params={"key": api_key},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            cands = data.get("candidates", [])
            if not cands:
                return ""
            parts = cands[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts).strip()

        # OpenAI-compatible: OpenAI, Groq, OpenRouter, Grok (xAI), OpenLLM
        headers = {"content-type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if provider_id == "openrouter":
            headers["HTTP-Referer"] = "https://lumo-support.streamlit.app"
            headers["X-Title"] = "Lumo Support Copilot"
        oai_messages = []
        if system_text:
            oai_messages.append({"role": "system", "content": system_text})
        oai_messages.extend(convo)
        resp = client.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json={
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": oai_messages,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            return "".join(str(c.get("text", "")) for c in content if isinstance(c, dict)).strip()
        return str(content).strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """Safely parse the first JSON object from an LLM response."""
    if not text:
        return {}
    m = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    if not m:
        return {}
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}

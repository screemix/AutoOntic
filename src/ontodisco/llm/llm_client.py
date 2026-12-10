"""Build LLMTripletExtractor kwargs from a pipeline config (no heavy imports)."""

import logging
import os

logger = logging.getLogger(__name__)

# Steps outside run_pipeline that read llm.stage_models too.
SCRIPT_STAGES = ("extraction", "grounding_filter")


def stage_model(llm, stage: str) -> str:
    """Model of one step: llm.stage_models[stage], else llm.model."""
    return (getattr(llm, "stage_models", None) or {}).get(stage) or llm.model


def llm_client_kwargs(config, model: str | None = None) -> dict:
    """LLMTripletExtractor kwargs from config.llm and the environment.

    The key env var is required for OpenAI-compatible providers; for
    ``provider: anthropic`` it is optional (the SDK falls back to the
    credentials of ``ant auth login``). ``model`` overrides ``llm.model``
    (a step listed in ``llm.stage_models``)."""
    llm = config.llm
    api_key = os.environ.get(llm.api_key_env) if llm.api_key_env else None
    provider = getattr(llm, "provider", "openai")
    if not api_key and provider not in ("anthropic", "claude_cli"):
        raise RuntimeError(f"Environment variable {llm.api_key_env!r} (config.llm.api_key_env) is not set")
    proxy = os.environ.get(llm.proxy_key_env) if llm.proxy_key_env else None
    if llm.proxy_key_env and not proxy:
        logger.warning("config.llm.proxy_key_env=%r is set but that environment variable is empty -- "
                       "proceeding without a proxy", llm.proxy_key_env)
    return {"api_key": api_key, "model": model or llm.model, "base_url": llm.base_url, "proxy": proxy,
            "language": config.language, "provider": provider, "effort": getattr(llm, "effort", None),
            "cli_path": getattr(llm, "cli_path", None),
            "cli_timeout": getattr(llm, "cli_timeout", None),
            "usage_limit_probe_seconds": getattr(llm, "usage_limit_probe_seconds", None),
            "usage_limit_max_wait_hours": getattr(llm, "usage_limit_max_wait_hours", None)}

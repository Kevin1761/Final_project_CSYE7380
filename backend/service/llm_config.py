"""
Shared settings for every LLM call.

Reasoning models spend time thinking before they answer. Extracting claims,
searching and reviewing short passages needs little of it, so calls ask for
LLM_REASONING_EFFORT (default "low"), which is noticeably faster than the
model's default. If a model rejects the parameter, the call is retried
without it and the parameter is not sent again.

Config: LLM_REASONING_EFFORT = minimal | low | medium | high, or empty to never send it.
"""
from __future__ import annotations

import logging
import os
import threading

log = logging.getLogger(__name__)

EFFORT = os.getenv("LLM_REASONING_EFFORT", "low").strip()
_effort_supported = True
_lock = threading.Lock()


def llm_call(method, **kwargs):
    """Call an OpenAI SDK method (e.g. client.responses.parse) with the shared settings."""
    global _effort_supported
    if EFFORT and _effort_supported:
        try:
            return method(**kwargs, reasoning={"effort": EFFORT})
        except Exception as exc:
            if "reasoning" not in str(exc).lower():
                raise
            with _lock:
                _effort_supported = False
            log.warning("Model rejected reasoning effort %r (%s); retrying without it", EFFORT, exc)
    return method(**kwargs)
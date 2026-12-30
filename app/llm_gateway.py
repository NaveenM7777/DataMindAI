"""
LLM gateway: one place that every model call goes through.

    your code -> Gateway -> (cache?) -> model 1 --fails--> model 2 --fails--> error
                       \\-> usage tracker (tokens, latency, cost, fallbacks)

What it adds on top of a plain API call:
  * retries with exponential backoff for temporary problems (rate limit, network)
  * automatic fallback to another model when one keeps failing or is unavailable
  * a short-lived cache for identical deterministic (temperature 0) requests
  * usage tracking: calls, tokens, latency, estimated cost, how often it fell back

A multi-provider tool such as LiteLLM does the same across OpenAI, Gemini and
others. Here everything runs on Groq, so a small gateway is enough.
"""

import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from langchain_core.callbacks import BaseCallbackHandler

# Groq's published paid rates (USD per 1M tokens). The free tier costs nothing;
# this shows what the same usage would cost.
PRICES_PER_MILLION = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
}


class GatewayError(Exception):
    """Every model in the chain failed."""


def retryable_errors():
    """Temporary problems: worth retrying, then worth trying another model."""

    import groq

    return (
        groq.RateLimitError,
        groq.APIConnectionError,
        groq.APITimeoutError,
        groq.InternalServerError,
    )


def model_missing_errors():
    """The model does not exist (any more): skip it immediately."""

    import groq

    return (groq.NotFoundError,)


# ----------------------------------------------------------------------
# Usage tracking
# ----------------------------------------------------------------------

@dataclass
class UsageRecord:

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency: float = 0.0
    cached: bool = False
    fallback: bool = False


class UsageTracker:

    def __init__(self, max_records=1000):

        self.records = []
        self.max_records = max_records
        self._lock = threading.Lock()

    def record(self, **fields):

        with self._lock:

            self.records.append(UsageRecord(**fields))

            if len(self.records) > self.max_records:

                self.records.pop(0)

    def reset(self):

        with self._lock:

            self.records.clear()

    def summary(self):

        with self._lock:

            records = list(self.records)

        live = [r for r in records if not r.cached]

        by_model = {}
        cost = 0.0

        for r in live:

            entry = by_model.setdefault(r.model, {"calls": 0, "tokens": 0})
            entry["calls"] += 1
            entry["tokens"] += r.prompt_tokens + r.completion_tokens

            price_in, price_out = PRICES_PER_MILLION.get(r.model, (0.0, 0.0))

            cost += (r.prompt_tokens * price_in + r.completion_tokens * price_out) / 1_000_000

        return {
            "calls": len(records),
            "live_calls": len(live),
            "cached_calls": len(records) - len(live),
            "fallback_calls": sum(1 for r in live if r.fallback),
            "prompt_tokens": sum(r.prompt_tokens for r in live),
            "completion_tokens": sum(r.completion_tokens for r in live),
            "avg_latency": (sum(r.latency for r in live) / len(live)) if live else 0.0,
            "estimated_cost_usd": cost,
            "by_model": by_model,
        }


usage_tracker = UsageTracker()


class UsageCallback(BaseCallbackHandler):
    """
    Plugs the usage tracker into LangChain / LangGraph runs, so the agent's
    model calls are counted too (tokens, latency, which model answered).
    """

    def __init__(self, tracker, primary_model, clock=time.monotonic):

        self.tracker = tracker
        self.primary_model = primary_model
        self.clock = clock
        self._started = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):

        self._started[run_id] = self.clock()

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):

        self._started[run_id] = self.clock()

    def on_llm_end(self, response, *, run_id, **kwargs):

        started = self._started.pop(run_id, None)

        latency = (self.clock() - started) if started is not None else 0.0

        for generations in response.generations:

            for generation in generations:

                message = getattr(generation, "message", None)

                usage = getattr(message, "usage_metadata", None) or {}

                metadata = getattr(message, "response_metadata", None) or {}

                model = metadata.get("model_name") or metadata.get("model") or self.primary_model

                self.tracker.record(
                    model=model,
                    prompt_tokens=int(usage.get("input_tokens", 0)),
                    completion_tokens=int(usage.get("output_tokens", 0)),
                    latency=latency,
                    fallback=model != self.primary_model,
                )


# ----------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------

class TTLCache:
    """Keeps up to `max_items` values for `ttl` seconds each."""

    def __init__(self, ttl, max_items=128, clock=time.monotonic):

        self.ttl = ttl
        self.max_items = max_items
        self.clock = clock
        self._items = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):

        with self._lock:

            item = self._items.get(key)

            if item is None:

                return None

            stored_at, value = item

            if self.clock() - stored_at >= self.ttl:

                del self._items[key]

                return None

            return value

    def set(self, key, value):

        with self._lock:

            self._items[key] = (self.clock(), value)
            self._items.move_to_end(key)

            while len(self._items) > self.max_items:

                self._items.popitem(last=False)

    def __len__(self):

        return len(self._items)


# ----------------------------------------------------------------------
# The gateway
# ----------------------------------------------------------------------

@dataclass
class GatewayResponse:

    response: object
    model: str
    cached: bool = False
    fallback_used: bool = False
    attempts: list = field(default_factory=list)   # what went wrong on the way


class Gateway:

    def __init__(self, models, client_factory, retries=1, backoff=1.0, sleep=time.sleep,
                 cache=None, tracker=None, clock=time.monotonic):

        self.models = list(models)
        self.client_factory = client_factory
        self.retries = retries
        self.backoff = backoff
        self.sleep = sleep
        self.cache = cache
        self.tracker = tracker if tracker is not None else usage_tracker
        self.clock = clock

    @staticmethod
    def _cache_key(models, messages, temperature, max_tokens):

        raw = json.dumps([models, messages, temperature, max_tokens], sort_keys=True, default=str)

        return hashlib.sha256(raw.encode()).hexdigest()

    def complete(self, messages, temperature=0.3, max_tokens=1024, tools=None,
                 tool_choice=None, models=None):

        models = list(models) if models else self.models

        cacheable = self.cache is not None and temperature == 0 and not tools

        key = self._cache_key(models, messages, temperature, max_tokens) if cacheable else None

        if cacheable:

            hit = self.cache.get(key)

            if hit is not None:

                self.tracker.record(model=hit.model, cached=True)

                return GatewayResponse(hit.response, hit.model, cached=True, fallback_used=hit.fallback_used)

        transient = retryable_errors()
        missing = model_missing_errors()

        problems = []

        for position, model in enumerate(models):

            kwargs = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }

            if tools is not None:

                kwargs["tools"] = tools
                kwargs["tool_choice"] = tool_choice or "auto"

            for attempt in range(self.retries + 1):

                started = self.clock()

                try:

                    response = self.client_factory().chat.completions.create(**kwargs)

                except missing as error:

                    problems.append(f"{model}: not available ({error})")

                    break

                except transient as error:

                    problems.append(f"{model}: {type(error).__name__}")

                    if attempt < self.retries:

                        self.sleep(self.backoff * (2 ** attempt))

                    continue

                latency = self.clock() - started

                usage = getattr(response, "usage", None)

                self.tracker.record(
                    model=model,
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    latency=latency,
                    fallback=position > 0,
                )

                result = GatewayResponse(response, model, fallback_used=position > 0, attempts=problems)

                if cacheable:

                    self.cache.set(key, result)

                return result

        raise GatewayError("All models failed: " + "; ".join(problems))

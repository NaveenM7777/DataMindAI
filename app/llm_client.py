"""
Single shared Groq client for the whole project.

Before: every module created its own Groq client.
Now:    every module imports from here, so the API key, the model name and
        (later) retries, fallback and cost tracking live in ONE place.
"""

from groq import Groq

from app.llm_gateway import Gateway, TTLCache, usage_tracker
from config.settings import (
    CACHE_MAX_ITEMS,
    CACHE_TTL_SECONDS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    GROQ_API_KEY,
    LLM_BACKOFF_SECONDS,
    LLM_FALLBACK_MODELS,
    LLM_MODEL,
    LLM_RETRIES,
)

_client = None
_gateway = None

MODEL_CHAIN = [LLM_MODEL] + LLM_FALLBACK_MODELS


def get_client():
    """Return the shared Groq client (created on first use)."""

    global _client

    if not GROQ_API_KEY:

        raise ValueError(
            "GROQ_API_KEY not found. Please add it to your .env file."
        )

    if _client is None:

        _client = Groq(api_key=GROQ_API_KEY)

    return _client


def get_gateway():
    """The shared gateway: fallback, retries, cache and usage tracking."""

    global _gateway

    if _gateway is None:

        _gateway = Gateway(
            models=MODEL_CHAIN,
            client_factory=lambda: get_client(),
            retries=LLM_RETRIES,
            backoff=LLM_BACKOFF_SECONDS,
            cache=TTLCache(CACHE_TTL_SECONDS, CACHE_MAX_ITEMS),
            tracker=usage_tracker,
        )

    return _gateway


def reset_gateway():
    """Forget the gateway (used by tests)."""

    global _gateway

    _gateway = None


def chat(
    messages,
    temperature=DEFAULT_TEMPERATURE,
    max_tokens=DEFAULT_MAX_TOKENS,
    tools=None,
    tool_choice=None,
    model=None,
):
    """
    Call the LLM through the gateway and return the raw response object.
    Use this when you need tool calls. `model` pins one specific model.
    """

    return get_gateway().complete(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        tools=tools,
        tool_choice=tool_choice,
        models=[model] if model else None,
    ).response


def chat_text(
    messages,
    temperature=DEFAULT_TEMPERATURE,
    max_tokens=DEFAULT_MAX_TOKENS,
    model=None,
):
    """Call the LLM and return only the reply text."""

    response = chat(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        model=model,
    )

    return response.choices[0].message.content


def send_message(system_context, chat_history, new_message):
    """
    system_context: str — dataset/app context to ground the model
    chat_history: list of {"role": "user"/"assistant", "content": str}
    new_message: str — the user's latest question

    Returns: str (the model's reply).
    """

    messages = [{"role": "system", "content": system_context}]

    for turn in chat_history:

        role = "user" if turn["role"] == "user" else "assistant"

        messages.append({"role": role, "content": turn["content"]})

    messages.append({"role": "user", "content": new_message})

    return chat_text(messages, temperature=0.7, max_tokens=1024)


def get_chat_model(temperature=0.2, max_tokens=1024, model=None):
    """LangChain chat model (used by the LangGraph agent). Same key and model."""

    if not GROQ_API_KEY:

        raise ValueError(
            "GROQ_API_KEY not found. Please add it to your .env file."
        )

    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model or LLM_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=GROQ_API_KEY,
    )


def get_fallback_chat_models(temperature=0.2, max_tokens=1024):
    """The same chat model on the fallback models (tried if the main one fails)."""

    return [
        get_chat_model(temperature, max_tokens, model=name)
        for name in LLM_FALLBACK_MODELS
    ]

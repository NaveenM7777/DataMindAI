"""
Single shared Groq client for the whole project.

Every module imports from here, so the API key, the model name,
retries and fallback live in one place.
"""

from groq import Groq

from config.settings import (
    GROQ_API_KEY,
    LLM_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_MAX_TOKENS,
)

_client = None

# Backup models, tried in order when the main model fails.
# Use the same name style as LLM_MODEL in config/settings.py.
FALLBACK_MODELS = ["openai/gpt-oss-20b"]


def get_client():
    """Return the shared Groq client (created on first use)."""

    global _client

    if not GROQ_API_KEY:

        raise ValueError("GROQ_API_KEY not found. Please add it to your .env file.")

    if _client is None:

        _client = Groq(api_key=GROQ_API_KEY)

    return _client


def chat(
    messages,
    temperature=DEFAULT_TEMPERATURE,
    max_tokens=DEFAULT_MAX_TOKENS,
    tools=None,
    tool_choice=None,
    model=None,
):
    """Call the LLM and return the raw response object (use for tool calls)."""

    kwargs = {
        "model": model or LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if tools is not None:

        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice or "auto"

    return get_client().chat.completions.create(**kwargs)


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
    """Send a chat turn and return the model reply as text.

    system_context is the dataset or app context given to the model.
    chat_history is a list of dicts that have a role and a content key.
    new_message is the latest question from the user.
    """

    messages = [{"role": "system", "content": system_context}]

    for turn in chat_history:

        role = "user" if turn["role"] == "user" else "assistant"

        messages.append({"role": role, "content": turn["content"]})

    messages.append({"role": "user", "content": new_message})

    return chat_text(messages, temperature=0.7, max_tokens=1024)


def get_chat_model(temperature=0.2, max_tokens=1024, model=None):
    """LangChain chat model used by the LangGraph agent."""

    if not GROQ_API_KEY:

        raise ValueError("GROQ_API_KEY not found. Please add it to your .env file.")

    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model or LLM_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=GROQ_API_KEY,
    )


def get_fallback_chat_models(temperature=0.2, max_tokens=1024):
    """Backup chat models for the agent. Empty list if there is no API key."""

    if not GROQ_API_KEY:

        return []

    return [
        get_chat_model(temperature, max_tokens, model=name)
        for name in FALLBACK_MODELS
        if name != LLM_MODEL
    ]
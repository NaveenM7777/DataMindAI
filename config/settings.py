"""
Central configuration for DataMind AI.

All LLM settings live here so that every module (AI Agent, RAG, tools)
uses the same model and the same API key.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------
# Groq (free tier, open-weight model)
# --------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# OpenAI's open-weight GPT-OSS model served by Groq.
# Can be changed from the .env file without touching code:
#   LLM_MODEL=openai/gpt-oss-20b
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

# If the main model is rate-limited or unavailable, the gateway tries these
# next (comma separated in .env). Groq's production models: gpt-oss-120b, gpt-oss-20b.
LLM_FALLBACK_MODELS = [
    name.strip()
    for name in os.getenv("LLM_FALLBACK_MODELS", "openai/gpt-oss-20b").split(",")
    if name.strip() and name.strip() != LLM_MODEL
]

# Where saved models are kept, and (optional) a SQLite file that keeps the
# agent's conversations between app restarts. Empty = keep memory in RAM only.
MODEL_DIR = os.getenv("MODEL_DIR", "saved_models")
AGENT_DB_PATH = os.getenv("AGENT_DB_PATH", "")

LLM_RETRIES = 1                 # extra attempts per model before moving on
LLM_BACKOFF_SECONDS = 1.0       # wait 1s, then 2s, 4s ...
CACHE_TTL_SECONDS = 600
CACHE_MAX_ITEMS = 128

# --------------------------------------------------------------------------
# Default generation settings
# --------------------------------------------------------------------------
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 1024

"""A small expander that shows what the LLM calls cost (shared by the pages)."""

import pandas as pd
import streamlit as st

from app.llm_gateway import usage_tracker
from config.settings import LLM_FALLBACK_MODELS, LLM_MODEL


def show_usage_panel():

    with st.expander("LLM usage and gateway (this server, since it started)"):

        summary = usage_tracker.summary()

        st.caption(
            f"Main model: **{LLM_MODEL}**. Fallback if it fails or is rate-limited: "
            f"**{', '.join(LLM_FALLBACK_MODELS) or 'none'}**."
        )

        left, middle, right, last = st.columns(4)

        left.metric("Calls", summary["live_calls"])
        middle.metric("Answered from cache", summary["cached_calls"])
        right.metric("Used fallback model", summary["fallback_calls"])
        last.metric("Avg latency", f"{summary['avg_latency']:.2f}s")

        tokens = summary["prompt_tokens"] + summary["completion_tokens"]

        st.caption(
            f"Tokens: {tokens:,} ({summary['prompt_tokens']:,} in, "
            f"{summary['completion_tokens']:,} out). Estimated cost at Groq's paid "
            f"rates: ${summary['estimated_cost_usd']:.4f} (the free tier costs nothing)."
        )

        if summary["by_model"]:

            table = pd.DataFrame(
                [{"Model": m, "Calls": v["calls"], "Tokens": v["tokens"]}
                 for m, v in summary["by_model"].items()]
            )

            st.dataframe(table, width="stretch", hide_index=True)

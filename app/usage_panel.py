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

        used = summary["live_calls"] + summary["failed_calls"]

        if not used and not summary["cached_calls"]:

            st.info("No model requests yet, so there are no metrics to show.")
            return

        st.caption("Provider: **Groq**")

        for column, (label, value) in zip(st.columns(4), [
            ("Total requests", used),
            ("Successful", summary["live_calls"]),
            ("Failed", summary["failed_calls"]),
            ("Retries", summary["retries"]),
        ]):
            column.metric(label, value)

        tokens = summary["prompt_tokens"] + summary["completion_tokens"]

        for column, (label, value) in zip(st.columns(4), [
            ("Input tokens", f"{summary['prompt_tokens']:,}" if tokens else "n/a"),
            ("Output tokens", f"{summary['completion_tokens']:,}" if tokens else "n/a"),
            ("Total tokens", f"{tokens:,}" if tokens else "n/a"),
            ("Used fallback model", summary["fallback_calls"]),
        ]):
            column.metric(label, value)

        latency = f"{summary['avg_latency']:.2f}s" if summary["live_calls"] else "n/a"

        st.caption(
            f"Answered from cache: {summary['cached_calls']}. Average latency: {latency}. "
            f"Estimated cost at Groq's paid rates: ${summary['estimated_cost_usd']:.4f}."
        )

        if summary["errors"]:

            st.markdown("**Recent gateway errors**")
            st.dataframe(pd.DataFrame(summary["errors"]), width="stretch", hide_index=True)

        if summary["by_model"]:

            table = pd.DataFrame(
                [{"Model": m, "Calls": v["calls"], "Tokens": v["tokens"]}
                 for m, v in summary["by_model"].items()]
            )

            st.dataframe(table, width="stretch", hide_index=True)

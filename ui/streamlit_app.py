"""Streamlit UI for the Ask API."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Allow `streamlit run ui/streamlit_app.py` from the repo root.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ui.api_client import AskApiError, ask_question, check_health

DEFAULT_API_URL = os.getenv("ASK_API_URL", "http://localhost:8000")
DEFAULT_SYSTEM_PROMPT = "You are a concise, helpful assistant."


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "api_url" not in st.session_state:
        st.session_state.api_url = DEFAULT_API_URL


def _render_sidebar() -> dict:
    with st.sidebar:
        st.header("Settings")
        api_url = st.text_input(
            "API base URL",
            value=st.session_state.api_url,
            help="FastAPI server that exposes /ask and /health",
        )
        st.session_state.api_url = api_url.strip() or DEFAULT_API_URL

        system_prompt = st.text_area(
            "System prompt",
            value=DEFAULT_SYSTEM_PROMPT,
            height=120,
        )
        temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.2, step=0.1)
        max_tokens = st.slider("Max tokens", min_value=64, max_value=4096, value=1024, step=64)

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Check API", use_container_width=True):
                try:
                    health = check_health(st.session_state.api_url)
                    st.success(f"API ok · model `{health.get('model', 'unknown')}`")
                except AskApiError as exc:
                    st.error(exc.message)
        with col_b:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

        st.caption("Start FastAPI with `uvicorn app.main:app --reload --port 8000`")

    return {
        "api_url": st.session_state.api_url,
        "system_prompt": system_prompt,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def _render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            meta = message.get("meta")
            if meta:
                st.caption(meta)


def main() -> None:
    st.set_page_config(
        page_title="Ask",
        layout="centered",
    )
    _init_state()
    settings = _render_sidebar()

    st.title("Ask")
    st.write("Chat UI for the FastAPI `/ask` endpoint powered by OpenAI.")

    _render_history()

    question = st.chat_input("Ask a question…")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                result = ask_question(
                    settings["api_url"],
                    question=question,
                    system_prompt=settings["system_prompt"],
                    temperature=settings["temperature"],
                    max_tokens=settings["max_tokens"],
                )
            except AskApiError as exc:
                error_text = exc.message
                if exc.status_code is not None:
                    error_text = f"[{exc.status_code}] {error_text}"
                st.error(error_text)
                if exc.detail is not None:
                    with st.expander("Error details"):
                        st.write(exc.detail)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": f"Error: {error_text}",
                        "meta": None,
                    }
                )
                return

            answer = result["answer"]
            model = result.get("model", "unknown")
            usage = result.get("usage") or {}
            total_tokens = usage.get("total_tokens")
            meta_parts = [f"model `{model}`"]
            if total_tokens is not None:
                meta_parts.append(f"{total_tokens} tokens")
            meta = " · ".join(meta_parts)

            st.markdown(answer)
            st.caption(meta)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "meta": meta,
                }
            )


if __name__ == "__main__":
    main()

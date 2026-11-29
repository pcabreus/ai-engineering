"""Streamlit chat interface for the software estimator (Session 3 exercise).

Run from this folder with:  streamlit run streamlit_app.py

It reuses the CAG logic of the FastAPI service (system prompt, static examples and
settings) and talks to the LLM provider directly, streaming the answer token by token.
"""

import os
import time
from collections.abc import Iterator

import streamlit as st
from dotenv import load_dotenv

# find_dotenv walks up from this file, so it also finds a shared .env kept outside the repo.
load_dotenv()

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"


def _apply_provider_defaults() -> None:
    """If no provider is set, use the one that has an API key available."""
    if os.getenv("LLM_PROVIDER"):
        return
    if os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        os.environ["LLM_PROVIDER"] = "anthropic"
        os.environ.setdefault("LLM_MODEL", DEFAULT_ANTHROPIC_MODEL)


_apply_provider_defaults()

from app.config import get_settings  # noqa: E402
from app.context.examples import ESTIMATION_EXAMPLES  # noqa: E402
from app.services.llm_service import MAX_TOKENS, build_system_prompt  # noqa: E402

st.set_page_config(page_title="Estimador de software", page_icon="🧮", layout="wide")


def stream_openai(settings, system_prompt: str, history: list[dict], stats: dict) -> Iterator[str]:
    """Yield text deltas from OpenAI and fill `stats` with usage once the stream ends."""
    from openai import OpenAI

    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    stream = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[{"role": "system", "content": system_prompt}, *history],
        max_tokens=MAX_TOKENS,
        stream=True,
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if chunk.usage:
            stats["input_tokens"] = chunk.usage.prompt_tokens
            stats["output_tokens"] = chunk.usage.completion_tokens
        if chunk.choices:
            choice = chunk.choices[0]
            if choice.delta.content:
                yield choice.delta.content
            if choice.finish_reason == "length":
                stats["truncated"] = True


def stream_anthropic(
    settings, system_prompt: str, history: list[dict], stats: dict
) -> Iterator[str]:
    """Yield text deltas from Anthropic and fill `stats` with usage once the stream ends."""
    from anthropic import Anthropic

    client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    with client.messages.stream(
        model=settings.LLM_MODEL,
        max_tokens=MAX_TOKENS,
        system=system_prompt,
        messages=history,
    ) as stream:
        yield from stream.text_stream
        final = stream.get_final_message()
    stats["input_tokens"] = final.usage.input_tokens
    stats["output_tokens"] = final.usage.output_tokens
    stats["truncated"] = final.stop_reason == "max_tokens"


def render_sidebar(settings, system_prompt: str) -> None:
    """Show the active system prompt, the injected CAG context and last-call metrics."""
    with st.sidebar:
        st.header("Contexto del modelo")
        st.caption(f"Proveedor: {settings.LLM_PROVIDER} · Modelo: {settings.LLM_MODEL}")

        with st.expander("System prompt activo"):
            st.text_area(
                "System prompt",
                value=system_prompt,
                height=320,
                disabled=True,
                label_visibility="collapsed",
            )

        with st.expander(f"Contexto estático CAG ({len(ESTIMATION_EXAMPLES)} ejemplos)"):
            tabs = st.tabs([f"Ej. {i}" for i in range(1, len(ESTIMATION_EXAMPLES) + 1)])
            for tab, example in zip(tabs, ESTIMATION_EXAMPLES, strict=True):
                with tab:
                    st.caption(example["meeting_summary"])
                    st.markdown(example["estimation"])

        st.subheader("Última llamada")
        last = st.session_state.last_call
        if last is None:
            st.caption("Todavía no hay ninguna llamada.")
            return
        col_a, col_b = st.columns(2)
        col_a.metric("Tokens de entrada", last["input_tokens"])
        col_b.metric("Tokens de salida", last["output_tokens"])
        col_a.metric("Tiempo", f"{last['seconds']:.1f} s")
        col_b.metric("Modelo", last["model"])

        if st.button("Nueva conversación", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_call = None
            st.rerun()


def main() -> None:
    try:
        settings = get_settings()
    except ValueError as exc:
        st.error(
            "Falta configuración: revisa que el .env tenga la API key del proveedor elegido.\n\n"
            f"{exc}"
        )
        st.stop()

    system_prompt = build_system_prompt()

    # Streamlit re-runs the whole script on every interaction, so state lives in session_state.
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_call", None)

    st.title("Estimador de software")
    st.caption("Pega la transcripción de una reunión y recibe una estimación de proyecto.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Pega aquí la transcripción de la reunión"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        stats: dict = {}
        stream_fn = stream_openai if settings.LLM_PROVIDER == "openai" else stream_anthropic
        start = time.perf_counter()
        with st.chat_message("assistant"):
            try:
                answer = st.write_stream(
                    stream_fn(settings, system_prompt, st.session_state.messages, stats)
                )
            except Exception as exc:  # network, auth, rate limit...
                st.session_state.messages.pop()  # keep the history consistent
                st.error(f"La llamada al LLM ha fallado: {exc}")
                st.stop()
            if stats.get("truncated"):
                st.warning("La respuesta se cortó por el límite de tokens de salida.")

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.last_call = {
            "model": settings.LLM_MODEL,
            "input_tokens": stats.get("input_tokens", 0),
            "output_tokens": stats.get("output_tokens", 0),
            "seconds": time.perf_counter() - start,
        }

    render_sidebar(settings, system_prompt)


main()

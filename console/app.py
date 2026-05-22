"""
Chainlit two-pane console.

Left rail (chat settings): the pipeline switcher.
Chat: canned-query buttons + answers with an inline retrieval trace.

Run with:  uv run chainlit run console/app.py
"""

from __future__ import annotations

import chainlit as cl

from console import ui_components
from console.canned_queries import QUERIES, by_id
from rag import config, pipelines

# The console opens on B0_naive — the script's B4 starts by watching the naive
# pipeline fail the engineered queries before the rebuild begins.
DEFAULT_PIPELINE = "B0_naive"


def _pipeline_options() -> list[str]:
    """All pipeline keys, for the settings dropdown."""
    return [key for key, _ in pipelines.list_pipelines()]


async def _run_query(query: str) -> None:
    """Run the active pipeline for one query and render answer + trace.

    Conversation history is kept in the user session so follow-up questions
    build on earlier turns.
    """
    pipeline_key = cl.user_session.get("pipeline") or DEFAULT_PIPELINE
    history: list[tuple[str, str]] = cl.user_session.get("history") or []

    async with cl.Step(name=f"Pipeline {pipeline_key}") as step:
        step.input = query
        try:
            result, answer = pipelines.run(pipeline_key, query, history)
        except Exception as exc:  # noqa: BLE001 — surface any wiring error to the demo
            await cl.Message(content=f"❌ **Error running {pipeline_key}:** {exc}").send()
            return
        step.output = f"{len(result.chunks)} chunks · {result.latency_ms:.0f} ms"

    # Record the turn so the next question can build on it.
    history = [*history, ("user", query), ("assistant", answer.answer)]
    cl.user_session.set("history", history[-12:])  # keep the last ~6 exchanges

    trace = cl.Text(
        name="Retrieval trace",
        content=ui_components.render_trace(result),
        display="side",
    )
    await cl.Message(
        content=ui_components.render_answer(answer),
        elements=[trace],
    ).send()


@cl.on_chat_start
async def start() -> None:
    """Show the welcome message, canned-query buttons and pipeline selector."""
    try:
        config.validate()
    except RuntimeError as exc:
        await cl.Message(content=f"⚠️ **Setup incomplete:** {exc}").send()

    cl.user_session.set("pipeline", DEFAULT_PIPELINE)
    cl.user_session.set("history", [])

    options = _pipeline_options()
    settings = cl.ChatSettings(
        [
            cl.input_widget.Select(
                id="pipeline",
                label="Active pipeline",
                values=options,
                initial_index=options.index(DEFAULT_PIPELINE),
            )
        ]
    )
    await settings.send()

    actions = [
        cl.Action(
            name="run_canned",
            payload={"query_id": q.id},
            label=f"{q.id} · {q.label}",
        )
        for q in QUERIES
    ]
    await cl.Message(
        content=(
            f"Active pipeline: **{DEFAULT_PIPELINE}**. Switch it from chat "
            f"settings (⚙️). Click a canned query, or type your own question."
        ),
        actions=actions,
    ).send()


@cl.on_settings_update
async def update_pipeline(settings: dict) -> None:
    """Store the pipeline the user picked in the settings dropdown."""
    pipeline_key = settings.get("pipeline", DEFAULT_PIPELINE)
    cl.user_session.set("pipeline", pipeline_key)
    await cl.Message(content=f"Switched to pipeline **{pipeline_key}**.").send()


@cl.action_callback("run_canned")
async def run_canned(action: cl.Action) -> None:
    """Run the canned query behind a clicked button."""
    query = by_id(action.payload["query_id"])
    await cl.Message(content=f"**{query.id}** — {query.text}").send()
    await _run_query(query.text)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Run the active pipeline for a free-text question."""
    await _run_query(message.content)

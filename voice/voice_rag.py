"""
Voice finale (script B9).

Gemini 3.1 Flash Live handles STT + reasoning + TTS in one model. The B5_full
pipeline is exposed to it as a callable tool — the model must retrieve grounded
context before answering any policy/booking/refund question.

Run with:  uv run python -m voice.voice_rag
(Requires the voice extra:  uv sync --extra voice)
"""

from __future__ import annotations

import asyncio

from rich.console import Console

from rag import config, pipelines
from voice.audio_io import play_audio, stream_microphone

console = Console()

SYSTEM = """You are MakeMyTrip's voice support agent.

For any policy, booking, or refund question, call query_mmt_rag first to retrieve
grounded context. Then answer based on what it returns.

If the tool returns no useful context, say "Let me transfer you to a human agent."

Keep replies under 3 sentences. Cite the specific section you used."""


def query_mmt_rag(question: str) -> str:
    """Tool exposed to the Live model: run B5_full and return the answer text."""
    _, answer = pipelines.run("B5_full", question)
    if not answer.answer:
        return "No useful context found."
    return answer.answer


async def run_voice_session() -> None:
    """Open a Gemini Live session, stream the mic, and play the model's audio."""
    from google import genai
    from google.genai import types

    # Route the Live session through Vertex AI or AI Studio per RAG_BACKEND.
    if config.USE_VERTEX:
        client = genai.Client(
            vertexai=True, project=config.GCP_PROJECT, location=config.GCP_LOCATION
        )
    else:
        client = genai.Client()
    live_config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM,
        tools=[query_mmt_rag],
    )

    console.print(f"[bold]Connecting to {config.GEMINI_LIVE_MODEL}…[/bold]")
    async with client.aio.live.connect(
        model=config.GEMINI_LIVE_MODEL, config=live_config
    ) as session:
        console.print("[green]Connected. Speak now — Ctrl+C to stop.[/green]")

        mic_task = asyncio.create_task(stream_microphone(session))
        try:
            async for response in session.receive():
                if response.data:
                    await play_audio(response.data)
        finally:
            mic_task.cancel()


def main() -> None:
    """CLI entrypoint."""
    config.validate()
    try:
        asyncio.run(run_voice_session())
    except KeyboardInterrupt:
        console.print("\n[dim]Voice session ended.[/dim]")


if __name__ == "__main__":
    main()

# voice/ — Gemini Live finale (optional)

The spoken-aloud closing demo for Session 3 (script block B9). Gemini 3.1 Flash
Live does speech-to-text, reasoning, and text-to-speech in one model; the
`B5_full` RAG pipeline is exposed to it as the `query_mmt_rag` tool.

Voice is **optional** — the console covers the full session without it.

## Install

Voice dependencies (`google-genai`, `sounddevice`, `numpy`) are an extra:

```bash
uv sync --extra voice
```

`sounddevice` needs microphone permission on macOS the first time it runs.

## Run

```bash
uv run python -m voice.voice_rag
```

Speak a policy/booking/refund question; the model retrieves grounded context
via `B5_full` and answers aloud. Ctrl+C to stop.

## Files

- `voice_rag.py` — Live session wiring + the `query_mmt_rag` tool
- `audio_io.py` — microphone capture (16 kHz) and speaker playback (24 kHz)

## Note on sample rates

Mic input is 16 kHz; the Live model outputs 24 kHz. The two use separate
`sounddevice` streams — don't reuse one for both.

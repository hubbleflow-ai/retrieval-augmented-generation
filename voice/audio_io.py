"""
Microphone capture and speaker playback for the Gemini Live session.

The mic and speaker run at different sample rates — mic input is 16 kHz, the
Live model outputs 24 kHz — so they use separate sounddevice streams. Do not
reuse one stream for both.
"""

from __future__ import annotations

import asyncio

import numpy as np
import sounddevice as sd

MIC_SAMPLE_RATE = 16000
SPEAKER_SAMPLE_RATE = 24000
_BLOCK_SIZE = 1600  # 100 ms of 16 kHz mono audio


async def stream_microphone(session, sample_rate: int = MIC_SAMPLE_RATE) -> None:
    """Capture mic input continuously and send it to the Live session.

    Audio is streamed as 16-bit PCM blocks. Runs until cancelled.
    """
    from google.genai import types

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes] = asyncio.Queue()

    def _callback(indata, _frames, _time, _status) -> None:
        # Called on sounddevice's thread — hand the block to the event loop.
        loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))

    with sd.RawInputStream(
        samplerate=sample_rate,
        blocksize=_BLOCK_SIZE,
        dtype="int16",
        channels=1,
        callback=_callback,
    ):
        while True:
            chunk = await queue.get()
            await session.send_realtime_input(
                audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={sample_rate}")
            )


async def play_audio(data: bytes, sample_rate: int = SPEAKER_SAMPLE_RATE) -> None:
    """Play 16-bit PCM audio bytes from the Live session through the speaker."""
    samples = np.frombuffer(data, dtype=np.int16)
    await asyncio.to_thread(sd.play, samples, sample_rate)
    await asyncio.to_thread(sd.wait)

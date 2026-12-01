"""Fast transcription for short audio clips (voice notes, commands).

The transcript comes back in the same HTTP response: no job, no polling, no webhook.
For longer audio use the regular transcription, ``client.transcription.create()``
(see transcription.py). The current clip limits are in the deAPI docs: https://docs.deapi.ai

A 404 or a 422 on ``model`` means synchronous transcription is not available for the
request (raised as ``SyncTranscriptionUnavailableError``); use the regular transcription.

Usage:
    export DEAPI_API_KEY="sk-dp-<id>-<secret>"
    python examples/transcription_sync.py voice-note.webm
"""

import sys
from pathlib import Path

from deapi_sdk import DeapiClient, SyncTranscriptionUnavailableError, ValidationError

audio = Path(sys.argv[1] if len(sys.argv) > 1 else "voice-note.webm")

with DeapiClient() as client:
    # Free quote, by duration (or pass source_file=audio)
    quote = client.transcription.transcribe_sync_price(duration_seconds=30)
    print(f"30 s of audio costs ${quote.price}")

    try:
        result = client.transcription.transcribe_sync(
            source_file=audio,   # Path, bytes or a binary file object (a plain str is rejected)
            ts_level="word",     # optional: segment | word (implies timestamps)
        )
    except SyncTranscriptionUnavailableError:
        print("Synchronous transcription is not available for this request; use transcription.create().")
        raise SystemExit(1) from None
    except ValidationError as e:
        # e.g. errors["source_file"]: the clip is too long or too large (the message states the
        # limit and points to transcription.create()), or the file type is not supported.
        print(e.message, e.errors)
        raise SystemExit(1) from None

    print(f"[{result.language}] {result.transcription}")
    print(f"{result.duration} s of audio, charged ${result.price}")
    for seg in result.segments or []:
        print(f"  [{seg.start} - {seg.end}] {seg.text}")
        for word in seg.words or []:
            print(f"      {word.start:>6} {word.word}")

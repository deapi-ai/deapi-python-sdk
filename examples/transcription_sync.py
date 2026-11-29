"""Fast transcription for short audio only: up to 60 seconds and 16 MiB per file.

The transcript comes back in the same HTTP response: no job, no polling, no webhook.
For voice notes, commands and short clips; for anything longer use the regular
transcription, ``client.transcription.create()`` (see transcription.py).

Synchronous transcription is in limited availability; accounts without access get a 404
or a 422 on ``model`` (raised as ``SyncTranscriptionUnavailableError``).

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
        print("Synchronous transcription is not available for this account; use transcription.create().")
        raise SystemExit(1) from None
    except (ValueError, ValidationError) as e:
        # ValueError: file over 16 MiB, refused before upload.
        # ValidationError: e.g. errors["source_file"] for a clip over 60 s or an unsupported type.
        # Both messages point to transcription.create() for longer audio.
        print(e)
        raise SystemExit(1) from None

    print(f"[{result.language}] {result.transcription}")
    print(f"{result.duration} s of audio, charged ${result.price}")
    for seg in result.segments or []:
        print(f"  [{seg.start} - {seg.end}] {seg.text}")
        for word in seg.words or []:
            print(f"      {word.start:>6} {word.word}")

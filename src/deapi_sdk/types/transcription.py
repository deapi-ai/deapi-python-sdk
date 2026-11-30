from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from deapi_sdk.transcript import TranscriptSegment


class TranscribeParams(BaseModel):
    """Params for the unified transcribe endpoint."""
    include_ts: bool
    model: str
    source_url: str | None = None
    source_file: str | None = None
    return_result_in_response: bool | None = None
    webhook_url: str | None = None


class SyncTranscriptionResult(BaseModel):
    """Result of ``transcription.transcribe_sync()`` (fast transcription of a short audio clip).

    The transcript itself; there is no job to poll.

    ``duration`` is the audio length in seconds (the billing unit) and ``price`` the amount
    charged in USD. ``ts_level`` and ``segments`` are set only when timestamps were requested;
    at ``ts_level="segment"`` the segments carry no ``words``. Words keep their punctuation.
    """

    model_config = ConfigDict(extra="allow")

    request_id: str
    transcription: str = ""
    duration: float | None = None
    language: str | None = None
    price: float | None = None
    ts_level: str | None = None
    segments: list[TranscriptSegment] | None = None

    @field_validator("transcription", mode="before")
    @classmethod
    def _none_to_empty(cls, value: Any) -> Any:
        return "" if value is None else value

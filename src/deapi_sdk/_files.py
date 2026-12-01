from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any, BinaryIO, TypeAlias

# Types accepted for file parameters. A plain ``str`` is intentionally NOT
# accepted: it must never be read as a filesystem path by default, so untrusted
# input handed to a server cannot make it read and exfiltrate an arbitrary local
# file. Pass a local file explicitly as ``Path(...)``, or pass ``bytes`` / an open
# binary file object, or a ``(filename, content)`` / ``(filename, content, content_type)``
# tuple as httpx takes it (the filename is only a label: nothing is read from disk).
FileContent: TypeAlias = bytes | BinaryIO
FileTuple: TypeAlias = tuple[str, FileContent] | tuple[str, FileContent, str | None]
FileInput: TypeAlias = Path | bytes | BinaryIO | FileTuple

_OCTET = "application/octet-stream"


def is_file_tuple(value: Any) -> bool:
    """True for a ``(filename, content)`` or ``(filename, content, content_type)`` tuple."""
    return isinstance(value, tuple) and len(value) in (2, 3) and isinstance(value[0], str)


def _guess(filename: str) -> str:
    return mimetypes.guess_type(filename)[0] or _OCTET


def normalize_file(file: FileInput, param_name: str = "file") -> tuple[str, bytes, str]:
    """Convert accepted file input types to httpx's expected tuple format.

    Accepts ``Path`` (read from disk), ``bytes``, a binary file object, or a
    ``(filename, content[, content_type])`` tuple whose content is ``bytes`` or a binary file
    object; without a content type (or with ``None``) it is guessed from the filename's
    extension. A plain ``str`` is rejected: wrap a local path in ``Path(...)`` so reading from
    disk is always an explicit choice, never an implicit side effect of a bare string.

    Returns:
        (filename, file_bytes, content_type)
    """
    if isinstance(file, str):
        raise TypeError(
            f"{param_name}: a plain str is not accepted as a file. Wrap a local path "
            "in Path(...), or pass bytes / an open binary file object. (A bare str is "
            "refused so untrusted input can't make a server read an arbitrary local file.)"
        )

    if isinstance(file, tuple):
        return _from_tuple(file, param_name)

    if isinstance(file, Path):
        return (file.name, file.read_bytes(), _guess(file.name))

    if isinstance(file, bytes):
        return (f"{param_name}.bin", file, "application/octet-stream")

    # BinaryIO / file-like object
    name = getattr(file, "name", None)
    if isinstance(name, str):
        filename = Path(name).name
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    else:
        filename = f"{param_name}.bin"
        content_type = "application/octet-stream"

    data = file.read()
    return (filename, data, content_type)


def _from_tuple(file: tuple[Any, ...], param_name: str) -> tuple[str, bytes, str]:
    if not is_file_tuple(file):
        raise TypeError(
            f"{param_name}: a file tuple is (filename, content) or (filename, content, content_type), "
            "with a str filename."
        )
    filename = Path(file[0]).name or f"{param_name}.bin"
    content = file[1]
    content_type = file[2] if len(file) == 3 else None
    if content_type is not None and not isinstance(content_type, str):
        raise TypeError(f"{param_name}: the content type in a file tuple must be a str or None.")
    if content_type is not None and any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in content_type):
        # It becomes a header line of the multipart part: no line breaks or other control characters.
        raise ValueError(f"{param_name}: the content type in a file tuple must not contain control characters.")
    if isinstance(content, (bytes, bytearray)):
        data = bytes(content)
    elif hasattr(content, "read") and not isinstance(content, str):
        data = content.read()
        if not isinstance(data, bytes):
            raise TypeError(f"{param_name}: the file object in a file tuple must be opened in binary mode.")
    else:
        raise TypeError(f"{param_name}: the content of a file tuple must be bytes or a binary file object.")
    return (filename, data, content_type or _guess(filename))


def normalize_files(
    files: list[FileInput] | FileInput,
    param_name: str = "file",
) -> list[tuple[str, bytes, str]]:
    """Normalize a single file or list of files."""
    if not isinstance(files, list):
        return [normalize_file(files, param_name)]  # a single file, a file tuple included
    return [normalize_file(f, param_name) for f in files]

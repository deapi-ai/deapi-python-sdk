from __future__ import annotations

import io
from pathlib import Path

import pytest

from deapi_sdk._files import normalize_file, normalize_files


class TestNormalizeFile:
    """A plain str is never read from disk; local files must be explicit."""

    def test_rejects_plain_str(self) -> None:
        with pytest.raises(TypeError, match="plain str is not accepted"):
            normalize_file("some/local/path.png", "image")  # type: ignore[arg-type]

    def test_rejects_str_that_looks_like_a_secret_path(self) -> None:
        # the exact thing the guard exists for: untrusted input on a server
        with pytest.raises(TypeError):
            normalize_file("/etc/passwd", "image")  # type: ignore[arg-type]

    def test_accepts_path(self, tmp_path: Path) -> None:
        p = tmp_path / "pic.png"
        p.write_bytes(b"png-bytes")
        name, data, content_type = normalize_file(p, "image")
        assert name == "pic.png"
        assert data == b"png-bytes"
        assert content_type == "image/png"

    def test_accepts_bytes(self) -> None:
        name, data, content_type = normalize_file(b"raw", "image")
        assert data == b"raw"
        assert name == "image.bin"
        assert content_type == "application/octet-stream"

    def test_accepts_binary_file_object(self) -> None:
        buf = io.BytesIO(b"abc")  # no .name attribute -> falls back to default name
        name, data, content_type = normalize_file(buf, "image")
        assert data == b"abc"
        assert name == "image.bin"

    def test_normalize_files_rejects_str_in_list(self) -> None:
        with pytest.raises(TypeError):
            normalize_files(["a.png"], "image")  # type: ignore[list-item]

    def test_normalize_files_accepts_paths(self, tmp_path: Path) -> None:
        p1 = tmp_path / "a.png"
        p1.write_bytes(b"a")
        p2 = tmp_path / "b.png"
        p2.write_bytes(b"b")
        out = normalize_files([p1, p2], "image")
        assert [t[1] for t in out] == [b"a", b"b"]


class TestFileTuples:
    """``(filename, content[, content_type])`` as httpx takes it; the filename is only a label."""

    def test_two_tuple_guesses_type_from_extension(self) -> None:
        assert normalize_file(("photo.png", b"png"), "image") == ("photo.png", b"png", "image/png")

    def test_three_tuple_keeps_given_type(self) -> None:
        assert normalize_file(("clip.bin", b"x", "audio/wav"), "audio") == ("clip.bin", b"x", "audio/wav")

    def test_three_tuple_none_type_is_guessed(self) -> None:
        assert normalize_file(("note.mp3", b"x", None), "audio") == ("note.mp3", b"x", "audio/mpeg")

    def test_unknown_extension_is_octet_stream(self) -> None:
        assert normalize_file(("blob", b"x"), "file")[2] == "application/octet-stream"

    def test_binary_file_object_content(self) -> None:
        # The MCP case: an in-memory buffer with a name, the type taken from the extension.
        assert normalize_file(("frame.webp", io.BytesIO(b"w")), "image") == ("frame.webp", b"w", "image/webp")

    def test_filename_is_not_a_path(self, tmp_path: Path) -> None:
        secret = tmp_path / "secret.txt"
        secret.write_bytes(b"do not read")
        name, data, _ = normalize_file((str(secret), b"given"), "image")
        assert name == "secret.txt" and data == b"given"  # never read from disk; directories dropped

    @pytest.mark.parametrize(
        "bad",
        [("a.png",), ("a.png", b"x", "image/png", {}), (b"a.png", b"x"), ("a.png", "text content"),
         ("a.png", io.StringIO("text")), ("a.png", b"x", 5)],
    )
    def test_bad_tuples_are_refused(self, bad: tuple) -> None:  # type: ignore[type-arg]
        with pytest.raises(TypeError):
            normalize_file(bad, "image")  # type: ignore[arg-type]

    def test_list_of_tuples(self) -> None:
        out = normalize_files([("a.png", b"1"), ("b.jpg", b"2", None)], "image")
        assert out == [("a.png", b"1", "image/png"), ("b.jpg", b"2", "image/jpeg")]

    def test_single_tuple_is_one_file(self) -> None:
        assert normalize_files(("a.png", b"1"), "image") == [("a.png", b"1", "image/png")]


class TestFileTupleContentType:
    @pytest.mark.parametrize("bad", ["image/png\r\nX-Extra: 1", "image/png\n", "image/\x00png", "image/png\x7f"])
    def test_control_characters_refused(self, bad: str) -> None:
        with pytest.raises(ValueError, match="control characters"):
            normalize_file(("a.png", b"x", bad), "image")

    def test_parameters_allowed(self) -> None:
        assert normalize_file(("a.txt", b"x", "text/plain; charset=utf-8"), "f")[2] == "text/plain; charset=utf-8"

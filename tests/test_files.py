from pathlib import Path

import pytest
from pypdf import PdfWriter

from app.tools.base import ToolError
from app.tools.files import (
    ReadCvArgs,
    WriteCoverLetterArgs,
    read_cv,
    resolve_in_sandbox,
    write_cover_letter,
)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """A throwaway DATA_DIR so tests never touch the real data/ folder."""
    (tmp_path / "private").mkdir()
    (tmp_path / "cover_letters").mkdir()
    return tmp_path


# ---------- sandbox ----------

ESCAPES = [
    "../secret.txt",
    "../../etc/passwd",
    "letters/../../escape.md",
    "..\\..\\windows.md",
]
ABSOLUTE = ["/etc/passwd", "C:\\Windows\\win.ini", "C:/temp/x.md", "\\\\server\\share\\x.md"]


@pytest.mark.parametrize("bad", ESCAPES + ABSOLUTE)
def test_sandbox_rejects_escapes_and_absolute_paths(bad: str, data_dir: Path):
    with pytest.raises(ToolError):
        resolve_in_sandbox(bad, data_dir / "cover_letters")


def test_sandbox_allows_subfolders(data_dir: Path):
    path = resolve_in_sandbox("2026/acme.md", data_dir / "cover_letters")
    assert path.is_relative_to(data_dir.resolve())


@pytest.mark.parametrize("bad", ESCAPES + ABSOLUTE)
def test_write_cover_letter_rejects_bad_paths(bad: str, data_dir: Path):
    with pytest.raises(ToolError):
        write_cover_letter(WriteCoverLetterArgs(filename=bad, content="hi"), data_dir)


@pytest.mark.parametrize("bad", ["../cover_letters/x.md", "/etc/passwd"])
def test_read_cv_rejects_bad_paths(bad: str, data_dir: Path):
    with pytest.raises(ToolError):
        read_cv(ReadCvArgs(filename=bad), data_dir)


# ---------- read_cv ----------


def test_read_cv_txt(data_dir: Path):
    (data_dir / "private" / "cv.txt").write_text("Python developer", encoding="utf-8")
    assert read_cv(ReadCvArgs(), data_dir) == "Python developer"


def test_read_cv_pdf_without_text_raises_clear_error(data_dir: Path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(data_dir / "private" / "cv.pdf", "wb") as f:
        writer.write(f)
    with pytest.raises(ToolError, match="no extractable text"):
        read_cv(ReadCvArgs(filename="cv.pdf"), data_dir)


def test_read_cv_missing(data_dir: Path):
    with pytest.raises(ToolError, match="No CV found"):
        read_cv(ReadCvArgs(), data_dir)


# ---------- write_cover_letter ----------


def test_write_cover_letter(data_dir: Path):
    args = WriteCoverLetterArgs(filename="acme.md", content="Dear Acme")
    msg = write_cover_letter(args, data_dir)
    assert (data_dir / "cover_letters" / "acme.md").read_text(encoding="utf-8") == "Dear Acme"
    assert "acme.md" in msg


def test_write_cover_letter_refuses_overwrite_by_default(data_dir: Path):
    args = WriteCoverLetterArgs(filename="acme.md", content="v1")
    write_cover_letter(args, data_dir)
    with pytest.raises(ToolError, match="already exists"):
        write_cover_letter(args, data_dir)


def test_write_cover_letter_rejects_other_extensions(data_dir: Path):
    with pytest.raises(ToolError, match=".md or .txt"):
        write_cover_letter(WriteCoverLetterArgs(filename="evil.py", content="x"), data_dir)

from concurrent.futures import ThreadPoolExecutor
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


def test_existing_letters_are_never_replaced(data_dir: Path):
    messages = [
        # `overwrite` no longer exists; a model that still sends it must not get its way
        write_cover_letter(
            WriteCoverLetterArgs.model_validate(
                {"filename": "acme.md", "content": f"v{i}", "overwrite": True}
            ),
            data_dir,
        )
        for i in (1, 2, 3)
    ]
    folder = data_dir / "cover_letters"
    names = ["acme.md", "acme_2.md", "acme_3.md"]
    assert [(folder / n).read_text(encoding="utf-8") for n in names] == ["v1", "v2", "v3"]
    assert messages[0] == "Saved cover letter to data/cover_letters/acme.md"
    assert "data/cover_letters/acme_2.md" in messages[1]
    assert "acme.md already existed and was not changed" in messages[1]


def test_parallel_letters_with_the_same_name_are_all_kept(data_dir: Path):
    # In an existing folder: while a *new* folder is being created by another thread, Windows
    # can make resolve() return a "\\?\\" path, which the sandbox refuses (it fails safe).
    args = [WriteCoverLetterArgs(filename="a.md", content=str(i)) for i in range(20)]
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(lambda a: write_cover_letter(a, data_dir), args))
    files = list((data_dir / "cover_letters").iterdir())
    assert {f.read_text(encoding="utf-8") for f in files} == {str(i) for i in range(20)}


def test_overwrite_is_not_offered_to_the_model():
    assert "overwrite" not in WriteCoverLetterArgs.model_json_schema()["properties"]


def test_write_cover_letter_rejects_other_extensions(data_dir: Path):
    with pytest.raises(ToolError, match=".md or .txt"):
        write_cover_letter(WriteCoverLetterArgs(filename="evil.py", content="x"), data_dir)

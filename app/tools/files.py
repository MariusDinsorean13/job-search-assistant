"""Filesystem tools: read the CV and write cover letters, sandboxed to DATA_DIR.

Security model: the LLM chooses file names, and LLM output is untrusted input.
Every path goes through `resolve_in_sandbox`, which rejects absolute paths and
anything that resolves (after following "..", symlinks) outside the allowed folder.
"""

from pathlib import Path, PurePath

from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config import get_settings
from app.tools.base import ToolError

CV_DIR = "private"
LETTERS_DIR = "cover_letters"
CV_EXTENSIONS = {".pdf", ".txt", ".md"}
LETTER_EXTENSIONS = {".md", ".txt"}
MAX_CV_CHARS = 20_000  # keep the prompt (and token cost) bounded


def resolve_in_sandbox(relative: str, base: Path) -> Path:
    """Return `base / relative` as an absolute path, or raise ToolError if it escapes `base`."""
    candidate = PurePath(relative)
    # `anchor` is non-empty for "/etc/passwd", "C:\\x" and "\\\\server\\share" alike;
    # `is_absolute()` alone misses "/etc/passwd" on Windows.
    if candidate.anchor:
        raise ToolError(f"Absolute paths are not allowed: {relative!r}")

    base = base.resolve()
    target = (base / candidate).resolve()
    if not target.is_relative_to(base):
        raise ToolError(f"Path escapes the sandbox: {relative!r}")
    return target


def _data_dir(data_dir: Path | None) -> Path:
    return data_dir if data_dir is not None else get_settings().data_dir


# ---------- read_cv ----------


class ReadCvArgs(BaseModel):
    """Read the user's CV from data/private. Supports .pdf, .txt and .md files."""

    filename: str | None = Field(
        default=None,
        description="CV file name inside data/private. Leave empty to use the first CV found.",
    )


def read_cv(args: ReadCvArgs, data_dir: Path | None = None) -> str:
    cv_dir = _data_dir(data_dir) / CV_DIR
    if args.filename:
        path = resolve_in_sandbox(args.filename, cv_dir)
    else:
        candidates = sorted(
            p for p in cv_dir.glob("*") if p.is_file() and p.suffix.lower() in CV_EXTENSIONS
        )
        if not candidates:
            raise ToolError("No CV found in data/private (expected a .pdf, .txt or .md file).")
        path = candidates[0]

    if not path.is_file():
        raise ToolError(f"CV file not found: {args.filename!r}")
    if path.suffix.lower() not in CV_EXTENSIONS:
        raise ToolError(f"Unsupported CV format {path.suffix!r}; use .pdf, .txt or .md.")

    if path.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except PdfReadError as e:
            raise ToolError(f"Could not read PDF {path.name!r}: {e}") from e
    else:
        text = path.read_text(encoding="utf-8")

    text = text.strip()
    if not text:
        raise ToolError(f"{path.name!r} contains no extractable text (scanned PDF?).")
    if len(text) > MAX_CV_CHARS:
        text = text[:MAX_CV_CHARS] + "\n[...truncated]"
    return text


# ---------- write_cover_letter ----------


class WriteCoverLetterArgs(BaseModel):
    """Save a cover letter as a .md or .txt file in data/cover_letters."""

    filename: str = Field(
        description="File name, e.g. 'acme_backend_dev.md'. Must end in .md or .txt.",
        min_length=1,
        max_length=120,
    )
    content: str = Field(description="Full text of the cover letter.", min_length=1)
    overwrite: bool = Field(default=False, description="Replace the file if it already exists.")


def write_cover_letter(args: WriteCoverLetterArgs, data_dir: Path | None = None) -> str:
    letters_dir = _data_dir(data_dir) / LETTERS_DIR
    path = resolve_in_sandbox(args.filename, letters_dir)

    if path.suffix.lower() not in LETTER_EXTENSIONS:
        raise ToolError("Cover letters must be saved as .md or .txt.")
    if path.exists() and not args.overwrite:
        raise ToolError(f"{args.filename!r} already exists; choose another name or set overwrite.")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(args.content, encoding="utf-8")
    return f"Saved cover letter to data/{LETTERS_DIR}/{path.relative_to(letters_dir.resolve())}"

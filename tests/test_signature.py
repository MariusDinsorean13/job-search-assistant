"""Cover letters may only be signed with the name in the CV."""

import pytest

from app.agent.loop import SYSTEM_PROMPT
from app.graph.prompt import GITHUB_PROMPT
from app.tools.base import ToolError
from app.tools.files import WriteCoverLetterArgs, write_cover_letter
from app.tools.signature import find_signature, name_is_in_cv


@pytest.mark.parametrize(
    "ending, name",
    [
        ("Sincerely,\nAlex Example", "Alex Example"),
        ("Best regards, Alex Example", "Alex Example"),
        ("Kind regards,\n\n**Alex Example**\nalex@mail.example", "Alex Example"),
        ("Yours faithfully\nAlex Example, BSc student", "Alex Example"),
        ("Cu stimă,\nȘtefan Pop", "Ștefan Pop"),
        ("Best,\nAlex", "Alex"),
        ("Sincerely,\n[Your Name]", "[Your Name]"),
        ("Thank you for your time and consideration.", None),
        ("Best practices matter to me.", None),
        ("Sincerely,", None),
    ],
)
def test_find_signature(ending, name):
    assert find_signature(f"Dear team,\n\nI like Python.\n\n{ending}") == name


@pytest.mark.parametrize(
    "name, ok",
    [
        ("Alex Example", True),
        ("Example Alex", True),
        ("ALEX M. EXAMPLE", True),
        ("Stefan Example", True),  # the CV has "Ștefan"
        ("Marius Example", False),
        ("[Your Name]", False),
        ("A.", False),
    ],
)
def test_name_is_in_cv(name, ok):
    assert name_is_in_cv(name, "A lex Ștefan EXAMPLE\nPython developer") is ok


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "cv.txt").write_text("Alex Example\nPython", encoding="utf-8")
    return tmp_path


def letter(signature: str) -> WriteCoverLetterArgs:
    return WriteCoverLetterArgs(filename="a.md", content=f"Dear Acme\n\nSincerely,\n{signature}")


def test_wrong_signature_is_refused_and_nothing_is_written(data_dir):
    with pytest.raises(ToolError, match="signed 'Marius GitHub'.*not in the user's CV"):
        write_cover_letter(letter("Marius GitHub"), data_dir)
    assert not (data_dir / "cover_letters").exists()
    assert "Saved" in write_cover_letter(letter("Alex Example"), data_dir)


def test_without_a_cv_there_is_nothing_to_compare(data_dir):
    (data_dir / "private" / "cv.txt").unlink()
    assert "Saved" in write_cover_letter(letter("Anyone"), data_dir)


def test_prompt_names_the_source_of_the_name():
    assert "Sign cover letters with the name in the CV" in SYSTEM_PROMPT
    assert "Never take the user's name from GitHub" in GITHUB_PROMPT

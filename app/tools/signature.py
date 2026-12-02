"""Finds who signed a cover letter, and checks that the name is in the CV."""

import re
import unicodedata

# "Best regards," or "Cu stimă, Ana Pop": a closing, then maybe the name on the same line
CLOSING = re.compile(
    r"^(?:(?:(?:yours|best|kind|warm|with|many|kindest|warmest)\s+)*"
    r"(?:sincerely|faithfully|truly|regards|respectfully|wishes|cheers)(?:\s+yours)?"
    r"|best(?=,)"
    r"|cu\s+(?:stim[aă]|respect|considera[tț]ie|drag))\b\s*[,.!]?\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
MAX_NAME_WORDS = 5  # longer text after a closing word is a sentence, not a name


def find_signature(letter: str) -> str | None:
    """The name after the last closing line, or None if the letter isn't signed."""
    lines = [line.strip(" \t*_>") for line in letter.splitlines()]
    lines = [line for line in lines if line]
    for i in range(len(lines) - 1, -1, -1):
        match = CLOSING.match(lines[i])
        if not match:
            continue
        rest = match["rest"] or (lines[i + 1] if i + 1 < len(lines) else "")
        name = re.split(r"[,|(–—]| - ", rest)[0].strip()  # without a title after the name
        if name and len(name.split()) <= MAX_NAME_WORDS:
            return name
    return None


def _squash(text: str) -> str:
    """Lowercase letters and digits only, without accents: "Ștefan" -> "stefan"."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if c.isalnum()).casefold()


def name_is_in_cv(name: str, cv_text: str) -> bool:
    """True if every word of the name appears in the CV, in any order.

    The CV is compared without spaces, because PDF text can contain "M arius".
    """
    words = [w for w in map(_squash, name.split()) if len(w) > 1]  # skip initials
    cv = _squash(cv_text)
    return bool(words) and all(word in cv for word in words)

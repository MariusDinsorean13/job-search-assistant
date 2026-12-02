"""How much experience does a job ask for? Plain rules on its title and description.

Why a heuristic and not an LLM call: it is free (no quota), instant, gives the same answer
every time, and can be tested offline with a table of examples. Job posts state this in few,
regular ways ("Senior", "5+ years"). The price: unusual wording is missed, and then the job
counts as "not stated" and is not moved down.
"""

import re
from typing import Literal

from pydantic import BaseModel

Level = Literal["junior", "senior", "not stated"]

JUNIOR = re.compile(
    r"\b(junior|jr|intern|internship|trainee|graduate|entry[\s-]?level|"
    r"[iî]ncep[aă]tor|stagiar|stagiu)\b",
    re.IGNORECASE,
)
SENIOR = re.compile(
    r"\b(senior|sr|principal)\b"
    r"|\blead\b(?!\s+(generation|gen)\b)"
    # "Staff Engineer" is a level, "Kitchen Staff" is not
    r"|\bstaff\s+(\w+\s+){0,3}(engineer|developer|scientist|architect|programmer)\b",
    re.IGNORECASE,
)

# "5+ years", "3-5 years", "8 years", "minim 2 ani". For a range, the lower number counts.
YEARS = re.compile(
    r"(?P<intro>\b(?:at least|minimum(?: of)?|min\.?|minim|cel pu[tț]in|over|peste)\s+)?"
    r"(?<![\d.,$€-])(?P<years>\d{1,2})\s*(?P<open>\+|(?:-|–|to|la)\s*\d{1,2}\s*\+?)?\s*"
    # Only looks ahead at the text after it, because the next number may start there
    r"(?:de\s+)?(?:years?|yrs?|ani)\b(?=(?P<after>.{0,40}))",
    re.IGNORECASE | re.DOTALL,
)
EXPERIENCE = re.compile(r"experien", re.IGNORECASE)
# "20 years in business", "18 years old": about the company or the person, not the job
NOT_EXPERIENCE = re.compile(
    r"^\s*(old\b|of age|in business|of history|history|on the market|pe pia[tț])", re.IGNORECASE
)
MAX_PLAUSIBLE = 15

SENIOR_YEARS = 5  # assumed for a senior title


class Seniority(BaseModel):
    level: Level
    years_required: int | None  # as stated in the text

    @property
    def effective_years(self) -> int:
        """Years of experience the job probably wants; 0 if nothing is stated."""
        return effective_years(self.level, self.years_required)


def effective_years(level: str | None, years_required: int | None) -> int:
    # A junior title wins over the text: scraped postings often contain pieces of other jobs
    # (a real one, "Junior Python Developer", also said "7+ years" for a Scrum Master)
    if level == "junior":
        return 0
    years = years_required or 0
    return max(years, SENIOR_YEARS) if level == "senior" else years


def parse_years(text: str) -> int | None:
    """The highest number of years of experience the text asks for."""
    found = []
    for match in YEARS.finditer(text):
        years, after = int(match["years"]), match["after"]
        # A bare "2 years" may be a contract length: it needs "+", a range, "minimum" or
        # the word "experience" in the same sentence
        stated = match["open"] or match["intro"] or EXPERIENCE.search(re.split(r"[.;\n]", after)[0])
        if stated and years <= MAX_PLAUSIBLE and not NOT_EXPERIENCE.search(after):
            found.append(years)
    return max(found, default=None)


def parse_seniority(title: str, description: str | None) -> Seniority:
    # "Junior/Senior Developer" is open to juniors, so junior wins
    level: Level = "not stated"
    if JUNIOR.search(title):
        level = "junior"
    elif SENIOR.search(title):
        level = "senior"
    return Seniority(level=level, years_required=parse_years(f"{title}\n{description or ''}"))

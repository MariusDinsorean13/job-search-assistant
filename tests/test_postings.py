"""The posting filter, mostly on titles and URLs recorded from real searches."""

import pytest

from app.tools.postings import is_posting

POSTINGS = [
    ("Junior Python Developer - 1016 - Remote", "https://www.tealhq.com/job/junior-python_7ea1"),
    ("Python Developer(Mid Junior) – Torc", "https://up2staff.com/python-developermid-at-torc"),
    (
        "Python Developer at TaskVerse — United States | LinkedIn Jobs",
        "https://www.linkedin.com/jobs/view/python-developer-at-taskverse-4496029819",
    ),
    ("Junior Software Developer | Built In", "https://builtin.com/job/junior-developer/12596675"),
    ("Python Intern - Ferrodata", "https://ferrodata.example/jobs/python-intern-2027"),
    ("Programator Python | eJobs", "https://www.ejobs.ro/user/locuri-de-munca/programator/1"),
    ("Developer", "https://netflix.com/careers/1"),  # ends with "x.com", but is not X
    ("(untitled)", "https://company.example/careers/123"),
]

NOT_POSTINGS = [
    ("Heyst on Instagram: JUNIOR PYTHON DEVELOPER", "https://www.instagram.com/p/DgXWw-CFvhg"),
    ("Hiring: Junior Python", "https://www.linkedin.com/posts/someone-123_hiring"),
    ("Python job", "https://m.facebook.com/groups/1"),
    ("Remote Python Jobs in Web3 - Nov 2026", "https://web3.career/python+remote-jobs"),
    ("Remote Entry-level Backend Engineer Jobs ($60K)", "https://r.example/jobs/entry-level"),
    ("Flexible Python Dev Remote Jobs", "https://www.indeed.com/q-python-dev-remote-jobs.html"),
    ("Python fastapi in Remote", "https://www.simplyhired.com/search?q=python+fastapi&l=remote"),
    ("Careers at Acme", "https://acme.example/jobs/"),
    ("120 locuri de muncă Python", "https://ejobs.example/python"),
    ("FastAPI", "https://tavily.com/knowledge/company/Rb62tpBzu7dX"),
]


@pytest.mark.parametrize("title, url", POSTINGS)
def test_postings_are_kept(title, url):
    assert is_posting(url, title)


@pytest.mark.parametrize("title, url", NOT_POSTINGS)
def test_social_posts_and_listing_pages_are_dropped(title, url):
    assert not is_posting(url, title)

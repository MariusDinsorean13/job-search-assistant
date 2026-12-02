"""Tells single job postings from the noise in web search results.

Deliberately simple rules on URL and title: they only drop what is *obviously* not a posting
(social media, "Top 207 Python jobs" listing pages). In doubt a result is kept.
"""

import re
from urllib.parse import urlsplit

SOCIAL_SITES = (
    "instagram.com", "facebook.com", "x.com", "twitter.com", "tiktok.com", "youtube.com",
    "reddit.com", "threads.net", "threads.com", "pinterest.com", "t.me",
)  # fmt: skip

# Pages that are not postings on sites that also have postings
OTHER_PAGES = re.compile(r"linkedin\.com/(posts|feed|pulse|in)/|tavily\.com/knowledge/")

# A URL that clearly points at one posting: /job/..., /jobs/view/123
POSTING_URL = re.compile(r"/job/[^/]|/jobs/view/")

# .../search, .../q-python-jobs.html, .../python+remote-jobs, .../jobs
LISTING_PATH = re.compile(r"/search(/|$)|/q-|(^|[/+_-])(jobs|joburi|vacancies)(\.html?)?/?$")

# "Remote Python Jobs in the US", "207 locuri de munca": the plural names a list of jobs
LISTING_TITLE = re.compile(r"\b(jobs|joburi|vacancies|locuri de munc[aă])\b", re.IGNORECASE)


def is_posting(url: str, title: str) -> bool:
    """False for social media posts and generic listing pages."""
    parts = urlsplit(url.lower())
    host = (parts.hostname or "").removeprefix("www.")
    if any(host == site or host.endswith("." + site) for site in SOCIAL_SITES):
        return False
    if OTHER_PAGES.search(host + parts.path):
        return False
    if POSTING_URL.search(parts.path):
        return True
    if LISTING_PATH.search(parts.path):
        return False
    # After " | " comes the site's name: "Python Developer | LinkedIn Jobs" is one posting
    return not LISTING_TITLE.search(title.split(" | ")[0])

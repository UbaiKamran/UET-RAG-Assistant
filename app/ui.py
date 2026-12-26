"""
app/ui.py - the look of the app: HTML pieces for the page.  Styles are in style.css.

The recurring element is a slide rule whose scale is the page numbers of the
prospectus. Its cursor moves to the page an answer comes from.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Iterable, List

from config import PROSPECTUS_PAGES, PROSPECTUS_SECTIONS

CSS_FILE = Path(__file__).with_name("style.css")

# (question, page the answer is on); hovering a question moves the cursor there
EXAMPLES = [
    ("How is the merit aggregate calculated?", 20),
    ("What are the semester 1 courses of Mechanical Engineering?", 59),
    ("Can I study Computer Science in Faisalabad?", 197),
    ("What is the first semester fee?", 240),
]


def _percent(page: float) -> str:
    return f"{100 * page / PROSPECTUS_PAGES:.2f}%"


def header() -> str:
    return ('<div class="brand"><span class="brand-name">UET Guidance</span>'
            '<span class="brand-by">Created by Ubai Kamran</span></div>')


def hero() -> str:
    starts = [start for start, _ in PROSPECTUS_SECTIONS] + [PROSPECTUS_PAGES + 1]
    sections = "".join(
        f'<span style="left:{_percent(a - 1)};width:{_percent(b - a)}">{escape(name)}</span>'
        for (a, name), b in zip(PROSPECTUS_SECTIONS, starts[1:]))
    numbers = "".join(f'<span style="left:{_percent(p)}">{p}</span>' for p in range(50, PROSPECTUS_PAGES, 50))
    # Hovering or focusing an example sets the cursor's page
    moves = "".join(
        f'.stApp:has(.st-key-example_{i} button:is(:hover,:focus-visible)) .rule{{--at:{page};--page:{page}}}'
        for i, (_, page) in enumerate(EXAMPLES))
    return f"""
<style>.rule{{--pages:{PROSPECTUS_PAGES}}}{moves}</style>
<h1 class="hero-title">Ask the UET prospectus anything</h1>
<p class="hero-text">Admissions, merit, fees, seats, departments and courses at UET Lahore, answered from the
Fall 2026 undergraduate prospectus. Every fact comes with its page number.</p>
<div class="rule" aria-hidden="true">
  <div class="rule-sections">{sections}</div>
  <div class="rule-ticks"></div>
  <div class="rule-numbers">{numbers}</div>
  <div class="rule-cursor"><span class="rule-page"></span></div>
</div>"""


def loading() -> str:
    return _strip('<i class="strip-cursor"></i>', "is-searching") + (
        '<p class="status" role="status">Opening the prospectus. '
        'The first visit after a quiet spell takes about a minute.</p>')


def searching() -> str:
    return _strip('<i class="strip-cursor"></i>', "is-searching") + (
        f'<p class="status" role="status">Searching {PROSPECTUS_PAGES} pages</p>')


def cited_pages(pages: Iterable[int], fresh: bool) -> str:
    """The small scale under an answer, marked at the cited pages."""
    pages = sorted(set(pages))
    marks = "".join(f'<i class="strip-mark" style="left:{_percent(p)};--n:{n}"></i>' for n, p in enumerate(pages))
    labels = ""
    for group in _groups(pages):
        text = ", ".join(map(str, group))
        labels += f'<span style="--x:{_percent(sum(group) / len(group))};--half:{len(text) * .28:.2f}rem">{text}</span>'
    return (_strip(marks, "is-fresh" if fresh else "", f"Cited: {page_list(pages)} of {PROSPECTUS_PAGES}")
            + f'<div class="strip-labels" aria-hidden="true">{labels}</div>')


def page_list(pages: List[int]) -> str:
    return f"page{'s' if len(pages) > 1 else ''} {', '.join(map(str, pages))}"


def footer() -> str:
    return ('<p class="footer">A student-made guide, not an official UET website. Confirm fees and dates at '
            '<a href="https://admission.uet.edu.pk" target="_blank" rel="noopener">admission.uet.edu.pk</a>.</p>')


def _strip(inside: str, state: str = "", label: str = "") -> str:
    role = f'role="img" aria-label="{escape(label)}"' if label else 'aria-hidden="true"'
    return f'<div class="strip {state}" {role}>{inside}</div>'


def _groups(pages: List[int], gap: int = 24) -> List[List[int]]:
    """Pages too close together to label separately on a phone share one label."""
    groups: List[List[int]] = []
    for p in pages:
        if groups and p - groups[-1][-1] < gap:
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups

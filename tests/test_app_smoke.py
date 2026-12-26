"""Smoke tests verifying all 8 pages in app/streamlit_app.py load cleanly."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from app.streamlit_app import PAGES


def test_streamlit_app_all_eight_pages_render_without_exception() -> None:
    assert PAGES == (
        "Home",
        "Executive Dashboard",
        "Data Explorer",
        "Statistical Analysis",
        "Hypothesis Testing",
        "Visualization",
        "AI Data Analyst",
        "Ask Your Data",
    )

    at = AppTest.from_file("app/streamlit_app.py", default_timeout=25)
    at.run()
    assert len(at.exception) == 0

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert len(at.exception) == 0, f"Page '{page_name}' raised exception: {at.exception}"

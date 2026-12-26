"""Smoke tests verifying all 8 grouped st.navigation pages in app/streamlit_app.py load cleanly."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from app.streamlit_app import PAGE_GROUPS, PAGES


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
    assert [group for group, _ in PAGE_GROUPS] == ["Overview", "Analysis", "AI Tools"]

    at = AppTest.from_file("app/streamlit_app.py", default_timeout=25)
    at.run()
    assert len(at.exception) == 0

    # Verify sidebar database status footer renders
    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "Database Status" in sidebar_md

    for _, items in PAGE_GROUPS:
        for title, _, url_path in items:
            at._page_hash = calc_hash(url_path)
            at.run()
            assert len(at.exception) == 0, f"Page '{title}' raised exception: {at.exception}"
            main_md = "\n".join(m.value for m in at.main.markdown)
            assert title in main_md or "InsightX Analytics Platform" in main_md

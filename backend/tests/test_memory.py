"""Memory formatting: summary + short-term window, limits, truncation."""

from app.services import rag_chain as rc


def test_summary_formatting():
    out = rc._format_summary({"up_to_turn": 4, "summary_text": "The party met Mira."})
    assert "through turn 4" in out
    assert "The party met Mira." in out
    assert "none yet" in rc._format_summary(None)


def test_window_order_and_content():
    turns = [{"turn": t, "content": f"[Turn {t}] Player: a{t}\nDM: d{t}"} for t in range(1, 9)]
    recent = turns[-5:]
    ctx = rc._format_recent_turns(recent)
    assert ctx.index("d4") < ctx.index("d8")


def test_empty_db_message():
    assert "none yet" in rc._format_recent_turns([])


def test_long_turn_truncated(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "short_term_max_chars", 50)
    out = rc._format_recent_turns([{"turn": 1, "content": "x" * 200}])
    assert "[truncated]" in out

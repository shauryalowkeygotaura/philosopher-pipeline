"""What the weekly restock believes is in stock."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import quotes
from scripts import maintain_pool


def test_a_quote_the_audit_blocked_is_not_stock(monkeypatch):
    """2026-12-27: Kant was reported with 5 quotes left. The audit had blocked all 5, so he could only replay."""
    good, blocked, unread = "A line that passed the audit.", "A line someone else wrote.", "A line nobody has checked yet."
    monkeypatch.setattr(quotes, "load_audit", lambda path=None: {
        quotes.canon(good): {"passed": True}, quotes.canon(blocked): {"passed": False}})
    pool = {"nobody": [{"quote": q} for q in (good, blocked, unread)]}
    assert maintain_pool.runway("Nobody", {}, pool) == 2
    assert maintain_pool.runway("Nobody", {"Nobody": {"used_quotes": [good]}}, pool) == 1

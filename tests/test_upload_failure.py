"""What a run leaves behind when Instagram does not take the reel."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline
import run_metrics
import uploader

QUOTE = "One must still have chaos in oneself to be able to give birth to a dancing star."


@pytest.fixture
def run(tmp_path, monkeypatch):
    """pipeline.main() with every network and render step replaced; returns (exit, state, metrics)."""
    for name in ("OUTPUT_DIR", "CACHE_PHOTOS", "CACHE_PAINTINGS", "CACHE_AUDIO"):
        monkeypatch.setattr(pipeline, name, tmp_path / name)
    font = tmp_path / "f.ttf"
    font.write_text("x")
    monkeypatch.setattr(pipeline, "FONT_PATH", font)
    monkeypatch.setattr(pipeline, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(pipeline, "STYLE", "kinetic")
    monkeypatch.setattr(run_metrics, "_RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(pipeline, "parse_philosophers", lambda p: ["Friedrich Nietzsche"])
    monkeypatch.setattr(pipeline, "parse_songs", lambda p: [{"url": "u", "label": "dark"}])
    monkeypatch.setattr(pipeline, "fetch_quote", lambda *a, **k: {"quote": QUOTE, "reframed": False, "theme": "suffering"})
    monkeypatch.setattr(pipeline, "fetch_slogan", lambda *a: "Chaos inside births dancing stars")
    monkeypatch.setattr(pipeline, "fetch_paintings", lambda *a: ["met-1.jpg"])
    monkeypatch.setattr(pipeline, "fetch_portraits", lambda *a: [])
    monkeypatch.setattr(pipeline, "_download_audio", lambda *a: "a.m4a")
    monkeypatch.setattr(pipeline, "compose_kinetic_v2", lambda *a, **k: Path(a[3]).write_bytes(b"mp4"))
    monkeypatch.setattr(pipeline, "compose_frame", lambda *a: None)
    monkeypatch.setattr(pipeline, "close_the_loop", lambda arms: {})

    def go():
        code = None
        try:
            pipeline.main(upload_now=True, single=False)
        except SystemExit as e:
            code = e.code
        return (code, json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["Friedrich Nietzsche"],
                json.loads((tmp_path / "runs/latest.json").read_text(encoding="utf-8")))
    return go


def test_a_refused_login_leaves_the_quote_unused_and_the_run_red(run, monkeypatch):
    def refused():
        raise RuntimeError("Your version of Instagram is out of date.")      # the real answer of 2026-11-12
    monkeypatch.setattr(uploader, "_get_client", refused)
    code, entry, metrics = run()
    assert entry["used_quotes"] == [] and entry["post_count"] == 0
    assert code and metrics["status"] == "error"


def test_an_error_after_login_keeps_the_quote_used(run, monkeypatch):
    """The reel may be live already: posting it again is worse than losing the quote."""
    class Client:
        def clip_upload(self, *a, **k):
            raise RuntimeError("answer could not be read")
    monkeypatch.setattr(uploader, "_get_client", Client)
    code, entry, metrics = run()
    assert entry["used_quotes"] == [QUOTE]
    assert code and metrics["status"] == "error"


def test_a_posted_reel_is_recorded_and_green(run, monkeypatch):
    class Client:
        def clip_upload(self, *a, **k):
            return None
    monkeypatch.setattr(uploader, "_get_client", Client)
    code, entry, metrics = run()
    assert (code, entry["used_quotes"], metrics["status"]) == (None, [QUOTE], "ok")

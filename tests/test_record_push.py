"""The steps that save a run's record, executed exactly as the workflows have them."""
import json
import os
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
BASH = next((b for b in (r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")) if b and Path(b).exists()), None)
STEPS = [("pipeline.yml", "Commit updated state"), ("quote-maintenance.yml", "Commit the restocked pool")]


def git(where, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *args],
                          cwd=where, check=True, capture_output=True, text=True).stdout


def run_step(tmp_path, workflow, name, theirs):
    """The step on a runner whose master moved on: `theirs` is what the other push changed."""
    step = (ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8").split(f"- name: {name}\n")[1]
    step = textwrap.dedent(re.split(r"\n\n      [-#]", step.split("run: |\n")[1])[0])
    git(tmp_path, "init", "-q", "--bare", "-b", "master", "origin.git")
    git(tmp_path, "clone", "-q", "origin.git", "owner")
    owner, runner = tmp_path / "owner", tmp_path / "runner"
    (owner / "runs").mkdir()
    for f, text in {"state.json": "{}\n", "philosophers.md": "Kant\n", "font.ttf": "a", "runs/quote_audit.json": "{}\n"}.items():
        (owner / f).write_text(text, newline="\n")
    git(owner, "add", "."); git(owner, "commit", "-qm", "one"); git(owner, "push", "-q", "origin", "HEAD:master")
    git(tmp_path, "clone", "-q", "--depth", "1", (tmp_path / "origin.git").as_uri(), "runner")   # as actions/checkout does
    for f, text in theirs.items():
        (owner / f).write_text(text, newline="\n")
    git(owner, "add", "."); git(owner, "commit", "-qm", "two"); git(owner, "push", "-q", "origin", "HEAD:master")
    (runner / "runs/quote_audit.json").write_text('{"ours": 1}\n', newline="\n")
    (runner / "font.ttf").write_text("downloaded again")        # the fonts are tracked and fetched on every run
    (tmp_path / "step.sh").write_text(step, newline="\n")
    r = subprocess.run([BASH, "-e", "../step.sh"], cwd=runner, env=dict(os.environ), capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr
    return lambda f: git(tmp_path / "origin.git", "show", f"master:{f}")


@pytest.mark.skipif(not BASH, reason="needs bash")
@pytest.mark.parametrize("workflow,name", STEPS)
def test_a_push_during_the_run_does_not_lose_the_record(tmp_path, workflow, name):
    show = run_step(tmp_path, workflow, name, {"runs/quote_audit.json": '{"theirs": 1}\n', "README.md": "x"})
    assert json.loads(show("runs/quote_audit.json")) == {"ours": 1}
    assert show("README.md") == "x"

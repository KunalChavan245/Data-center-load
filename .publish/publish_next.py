#!/usr/bin/env python3
"""Publish the next day's files from the `staging` branch to `main`: one plan entry per run, at most one per day.

Run from a clone of the repo:  python .publish/publish_next.py
"""
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

AUTHOR = ("Kunal Chavan", "91716309+KunalChavan245@users.noreply.github.com")
TZ = ZoneInfo("America/New_York")


def git(*args, binary=False):
    """Run git and return its output."""
    r = subprocess.run(["git", *args], check=True, capture_output=True, text=not binary)
    return r.stdout


def main():
    refs = "+refs/heads/*:refs/remotes/origin/*"  # all branches, even from a single-branch clone
    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        git("fetch", "--quiet", "--unshallow", "origin", refs)  # full history, to see which days are done
    else:
        git("fetch", "--quiet", "origin", refs)
    plan = json.loads(git("show", "origin/staging:.publish/plan.json"))
    git("checkout", "--quiet", "-B", "main", "origin/main")
    done = set(git("log", "--format=%s", "main").splitlines())
    today = datetime.datetime.now(TZ).date().isoformat()

    last_subject, last_date = git("log", "-1", "--format=%s%n%cI", "main").splitlines()
    last_day = datetime.datetime.fromisoformat(last_date).astimezone(TZ).date().isoformat()
    if last_subject in {e["message"] for e in plan} and last_day == today:
        print(f"Already published today ({today}): {last_subject}")
        return 0

    todo = [(i, e) for i, e in enumerate(plan, 1) if e["message"] not in done]
    if not todo:
        print(f"All {len(plan)} days are published. Nothing to do; this scheduled task can be deleted.")
        return 0
    day, entry = todo[0]
    for target, source in entry["files"].items():
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(git("show", f"origin/staging:{source}", binary=True))
        git("add", "--", target)
    env = {**os.environ, "GIT_AUTHOR_NAME": AUTHOR[0], "GIT_AUTHOR_EMAIL": AUTHOR[1],
           "GIT_COMMITTER_NAME": AUTHOR[0], "GIT_COMMITTER_EMAIL": AUTHOR[1]}
    subprocess.run(["git", "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", entry["message"]],
                   check=True, env=env)
    git("push", "--quiet", "origin", "main")
    print(f"Published day {day}/{len(plan)}: {entry['message']}")
    print("Files: " + ", ".join(entry["files"]))
    left = len(todo) - 1
    print(f"{left} day(s) left." if left else "That was the last day.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

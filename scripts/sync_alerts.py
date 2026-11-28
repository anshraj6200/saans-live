"""Turn pipeline alerts into GitHub issues (and close them once resolved).

Run inside GitHub Actions with GH_TOKEN set. Issues are matched by title, so the
same problem is never opened twice.
"""
import json
import subprocess
import sys
from pathlib import Path

PREFIX = "[Saans Live] "


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def main(run_url: str):
    alerts = json.loads(Path("data/alerts.json").read_text()) if Path("data/alerts.json").exists() else []
    open_issues = json.loads(gh("issue", "list", "--state", "open", "--limit", "100", "--json", "number,title"))
    by_title = {i["title"]: i["number"] for i in open_issues if i["title"].startswith(PREFIX)}
    active = set()
    for a in alerts:
        title = PREFIX + a["title"]
        active.add(title)
        body = f"**{a['severity'].upper()}** · {a['type']}\n\n{a['detail']}\n\nRaised by [this pipeline run]({run_url}). It closes automatically when a later run no longer reports it."
        if title in by_title:
            gh("issue", "comment", str(by_title[title]), "--body", f"Still happening in [this run]({run_url}): {a['detail']}")
        else:
            gh("issue", "create", "--title", title, "--body", body)
            print("opened:", title)
    for title, num in by_title.items():
        if title not in active:
            gh("issue", "close", str(num), "--comment", f"Resolved: not reported by [this run]({run_url}).")
            print("closed:", title)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")

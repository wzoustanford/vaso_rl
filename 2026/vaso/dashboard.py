"""Progress page for the experiment runs: http://127.0.0.1:8790

    ../venv/bin/python -m vaso.dashboard            (from 2026/)

Every folder runs/<tab>/ that holds a tab.json is one tab, oldest first. A new batch of experiments is a new
folder, so it appears as a new tab; earlier tabs and their data are never rewritten by this server (it only reads).
"""
import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def alive(tab_dir: Path) -> bool:
    """True if any runner of this tab (runs/<tab>/runner*.pid) is still a live process."""
    for pid_file in tab_dir.glob("runner*.pid"):
        try:
            os.kill(int(pid_file.read_text()), 0)
            return True
        except (OSError, ValueError):
            pass
    return False


def experiment_status(d: Path, spec: dict, runner_alive: bool) -> dict:
    rows = []
    if (d / "metrics.jsonl").exists():
        for line in (d / "metrics.jsonl").read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    result, config = read_json(d / "result.json"), read_json(d / "config.json")
    if result is not None:
        state = "done"
    elif (d / "error.txt").exists():
        state = "failed"
    elif config is not None:
        fresh = (d / "metrics.jsonl").exists() and time.time() - (d / "metrics.jsonl").stat().st_mtime < 300
        state = "running" if runner_alive and (fresh or time.time() - config["started"] < 300) else "stopped"
    else:
        state = "queued"
    last = rows[-1] if rows else {}
    seconds = (result or {}).get("seconds") or (time.time() - config["started"] if config and state == "running" else last.get("seconds"))
    return {**spec, "state": state, "epochs": len(rows), "last": last, "result": result, "seconds": seconds,
            "error": (d / "error.txt").read_text()[-600:] if state == "failed" else None}


def tab_status(d: Path) -> dict:
    tab = read_json(d / "tab.json", {})
    runner_alive = alive(d)
    exps = [experiment_status(d / e["name"], e, runner_alive) for e in tab.get("experiments", [])]
    notes = (d / "notes.md").read_text().strip().splitlines() if (d / "notes.md").exists() else []
    return {"name": d.name, "title": tab.get("title", d.name), "description": tab.get("description", ""),
            "created": tab.get("created"), "runner_alive": runner_alive, "experiments": exps,
            "table": read_json(d / "table.json"), "clip": read_json(d / "clip.json"), "notes": notes}


ONLY = None                                                   # --tabs: show only these tabs (a second tracker)


def status() -> dict:
    tabs = [tab_status(d) for d in RUNS.glob("*") if (d / "tab.json").exists() and (ONLY is None or d.name in ONLY)] if RUNS.exists() else []
    return {"time": time.time(), "tabs": sorted(tabs, key=lambda t: t["created"] or 0)}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/status.json"):
            body, kind = json.dumps(status()).encode(), "application/json"
        else:
            body, kind = (HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--tabs", default="", help="comma list of tab folders to show; empty = all")
    args = ap.parse_args()
    port, ONLY = args.port, (set(args.tabs.split(",")) if args.tabs else None)
    print(f"http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

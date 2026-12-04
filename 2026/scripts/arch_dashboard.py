"""Page for the small-architecture runs (scripts/small_arch.py): http://127.0.0.1:8791

    ../venv/bin/python scripts/arch_dashboard.py

Reads runs/<tab>/ for the tabs below (tab.json, and per run config.json, metrics.jsonl, result.json); never writes.
A run with "continue_from" is shown with its parent's rows first (epochs 1-100), then its own.
"""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
# the fourth tab shows the continued grid (its runs carry the first 100 epochs from small_arch4_seed42, which is unchanged)
TABS = ["small_arch_seed42", "small_arch2_seed42", "small_arch3_seed42", "small_arch4_cont_seed42", "small_arch5_seed42"]


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def alive(tab_dir) -> bool:
    for f in tab_dir.glob("runner.*.pid"):
        try:
            os.kill(int(f.read_text()), 0)
            return True
        except (OSError, ValueError):
            pass
    return False


def rows_of(d: Path) -> list:
    rows = []
    if (d / "metrics.jsonl").exists():
        for line in (d / "metrics.jsonl").read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def tab_status(name: str) -> dict:
    d = RUNS / name
    tab, runs = read_json(d / "tab.json", {}), []
    for spec in tab.get("experiments", []):
        own, result = rows_of(d / spec["name"]), read_json(d / spec["name"] / "result.json")
        parent = rows_of(RUNS / spec["continue_from"]) if spec.get("continue_from") else []
        state = "done" if result else "running" if own and alive(d) else "stopped" if own else "queued"
        runs.append({**spec, "state": state, "rows": parent + own, "result": result, "config": read_json(d / spec["name"] / "config.json"),
                     "resumed_at": parent[-1]["epoch"] if parent else None, "max_total": (parent[-1]["epoch"] if parent else 0) + spec["max_epochs"]})
    return {"name": name, "title": tab.get("title", name), "runs": runs}


def status() -> dict:
    return {"time": time.time(), "tabs": [tab_status(t) for t in TABS if (RUNS / t / "tab.json").exists()]}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body, kind = ((json.dumps(status()).encode(), "application/json") if self.path.startswith("/status.json")
                      else ((HERE / "arch_dashboard.html").read_bytes(), "text/html; charset=utf-8"))
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("http://127.0.0.1:8791")
    ThreadingHTTPServer(("127.0.0.1", 8791), Handler).serve_forever()

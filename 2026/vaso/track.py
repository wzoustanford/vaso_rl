"""Run records: runs/<name>/{config.json, metrics.jsonl} and the append-only results/ledger.csv."""
import csv
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def commit() -> str:
    out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


class Run:
    def __init__(self, name: str, config: dict):
        self.name, self.dir = name, ROOT / "runs" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps({**config, "commit": commit(), "started": time.time()}, indent=1))

    def log(self, **row):
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


def ledger_append(rows: list[dict], path: Path = ROOT / "results" / "ledger.csv"):
    """Adds rows; never rewrites earlier ones. Every row gets the time and the commit."""
    path.parent.mkdir(exist_ok=True)
    rows = [{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit(), **r} for r in rows]
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)

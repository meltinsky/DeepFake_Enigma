"""
Live status of the overnight pipeline.

The pipeline refreshes results/pipeline/status.html (open it in a browser: it reloads itself every 20 s) and status.json
every ~15 s while it runs: current step and attempt, steps done / pending / failed, training progress of every model
(epoch, validation accuracy, training time against its limit), an estimate of the time left and the tail of the current log.

    python -m src.pipeline.status                  # print the status once (from another terminal)
    python -m src.pipeline.status --watch          # refresh the printout every 10 s
    python -m src.pipeline.status --serve          # serve the status page at http://127.0.0.1:8000/status.html
    python -m src.pipeline.status --serve --host 0.0.0.0   # reachable from your phone on the same network (no password!)

The time left comes from results/pipeline/estimate.json (python -m src.pipeline.estimate); without it only the
elapsed times are shown.
"""

import argparse
import csv
import html
import json
import os
import threading
import time
from datetime import datetime, timedelta

from src.training.experiment import read_training_state
from src.utils.paths import MODELS_DIR, RESULTS_DIR

PIPELINE_DIR = RESULTS_DIR / "pipeline"
LOG_DIR = PIPELINE_DIR / "logs"
STATUS_JSON = PIPELINE_DIR / "status.json"
STATUS_HTML = PIPELINE_DIR / "status.html"
ESTIMATE_JSON = PIPELINE_DIR / "estimate.json"
HEARTBEAT_SECONDS = 15


def format_seconds(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m{seconds % 60:02d}s"


def log_path(step_id):
    return LOG_DIR / (step_id.replace("/", "__") + ".log")


def tail(path, lines=14):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [line.rstrip("\n") for line in f.readlines()[-lines:]]
    except OSError:
        return []


def training_progress(run, limit_hours=None):
    """Status of one training run from training_state.json and the last row of its history.csv."""
    state = read_training_state(MODELS_DIR / run)
    progress = {"run": run, "status": state.get("status", "pending"), "stop_reason": state.get("stop_reason"),
                "epoch": state.get("epochs_completed", 0), "elapsed_s": state.get("elapsed_seconds", 0),
                "limit_h": state.get("time_limit_hours") or limit_hours, "val_acc": None, "val_loss": None}
    histories = sorted((RESULTS_DIR / "training" / run).glob("experiment_*/history.csv"))
    if histories:
        try:
            with open(histories[-1], newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                progress["val_acc"], progress["val_loss"] = float(rows[-1]["val_acc"]), float(rows[-1]["val_loss"])
        except (OSError, ValueError, KeyError):
            pass
    return progress


def load_estimate():
    try:
        return json.loads(ESTIMATE_JSON.read_text(encoding="utf-8")).get("steps", {})
    except (OSError, json.JSONDecodeError):
        return {}


def collect(steps, state, current=None, started=None, profile=None):
    """Everything the status page shows, as a JSON-serializable dict."""
    estimate = load_estimate()
    rows, remaining = [], 0.0
    counts = {"done": 0, "failed": 0, "pending": 0, "running": 0}
    training = []
    for step in steps:
        record = state.get(step.id)
        status = "done" if step.is_done() else record.get("status", "pending")
        if current and current["id"] == step.id:
            status = "running"
        elif status == "running":
            status = "pending"                 # left over from a process that was interrupted
        status = status if status in counts else "pending"
        counts[status] += 1
        expected = (estimate.get(step.id) or {}).get("expected")

        if step.kind == "train":
            progress = training_progress(step.id.split("/", 1)[1])
            training.append(progress)
            if status != "done" and expected is not None:
                remaining += max(expected - progress["elapsed_s"], 0.0)
        elif status in ("pending", "failed") and expected is not None:
            remaining += expected
        elif status == "running" and expected is not None and current:
            remaining += max(expected - current.get("elapsed_s", 0.0), 0.0)
        rows.append({"id": step.id, "kind": step.kind, "status": status, "seconds": record.get("seconds"),
                     "attempts": record.get("attempts", 0), "expected_s": expected})

    data = {
        "updated": datetime.now().isoformat(timespec="seconds"), "pipeline_started": started, "profile": profile,
        "current": current, "counts": counts, "total_steps": len(steps), "steps": rows,
        "training": [t for t in training if t["status"] != "pending" or t["epoch"]],
        "estimate_available": bool(estimate),
        "eta_seconds": round(remaining) if estimate else None,
        "eta_time": (datetime.now() + timedelta(seconds=remaining)).isoformat(timespec="minutes") if estimate else None,
        "failures": [r["id"] for r in rows if r["status"] == "failed"],
        "log_tail": tail(log_path(current["id"])) if current else [],
    }
    return data


def render_text(data):
    c = data["counts"]
    lines = [f"Pipeline status ({data['updated']}) | profile: {data.get('profile') or '?'}",
             f"Steps: {c['done']}/{data['total_steps']} done, {c['running']} running, {c['failed']} failed, "
             f"{c['pending']} pending"]
    if data["eta_seconds"] is not None:
        lines.append(f"Estimated time left: {format_seconds(data['eta_seconds'])} (finish about {data['eta_time']})")
    else:
        lines.append("Estimated time left: unknown (run python -m src.pipeline.estimate)")
    if data["current"]:
        cur = data["current"]
        lines.append(f"Now: {cur['id']} (attempt {cur['attempt']}/{cur['attempts']}, "
                     f"{format_seconds(cur.get('elapsed_s', 0))})")
    for t in data["training"]:
        limit = f"/{t['limit_h']:g}h" if t["limit_h"] else ""
        acc = "" if t["val_acc"] is None else f" val acc {t['val_acc']:.4f}"
        lines.append(f"  train {t['run']:<38} {t['status']:<9} epoch {t['epoch']:<3}{acc} "
                     f"{t['elapsed_s'] / 3600:.2f}h{limit} {t['stop_reason'] or ''}")
    if data["failures"]:
        lines.append("Failed: " + ", ".join(data["failures"]))
    return "\n".join(lines)


COLORS = {"done": "#2e7d32", "running": "#1565c0", "failed": "#c62828", "pending": "#757575"}


def render_html(data):
    c, total = data["counts"], max(data["total_steps"], 1)
    steps = "".join(
        f"<tr><td>{html.escape(r['id'])}</td><td style='color:{COLORS[r['status']]}'><b>{r['status']}</b></td>"
        f"<td>{r['attempts'] or ''}</td><td>{format_seconds(r['seconds']) if r['seconds'] else ''}</td>"
        f"<td>{format_seconds(r['expected_s']) if r['expected_s'] else ''}</td></tr>" for r in data["steps"])
    training = ""
    for t in data["training"]:
        acc = "" if t["val_acc"] is None else f"{t['val_acc']:.4f}"
        limit = f" / {t['limit_h']:g} h" if t["limit_h"] else ""
        training += (f"<tr><td>{html.escape(t['run'])}</td><td>{t['status']}</td><td>{t['epoch']}</td><td>{acc}</td>"
                     f"<td>{t['elapsed_s'] / 3600:.2f} h{limit}</td><td>{html.escape(str(t['stop_reason'] or ''))}</td></tr>")
    cur = data["current"]
    now = (f"<b>{html.escape(cur['id'])}</b> attempt {cur['attempt']}/{cur['attempts']}, running "
           f"{format_seconds(cur.get('elapsed_s', 0))}") if cur else "idle (finished, stopped or not started)"
    eta = (f"{format_seconds(data['eta_seconds'])} (about {html.escape(data['eta_time'])})"
           if data["eta_seconds"] is not None else "unknown - run python -m src.pipeline.estimate")
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<title>DeepFake Enigma pipeline</title>
<style>body{{font-family:sans-serif;margin:1.5em}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:3px 8px;
text-align:left}}.bar{{background:#ddd;width:420px;height:16px}}.bar div{{background:#2e7d32;height:16px;width:{100 * c['done'] / total:.1f}%}}
pre{{background:#111;color:#ddd;padding:8px;max-width:900px;overflow:auto}}</style></head><body>
<h2>Pipeline status</h2>
<p>Updated {html.escape(data['updated'])} &middot; profile {html.escape(str(data.get('profile') or '?'))}</p>
<div class="bar"><div></div></div>
<p>{c['done']} / {data['total_steps']} steps done &middot; {c['running']} running &middot; <span style="color:#c62828">{c['failed']} failed</span> &middot; {c['pending']} pending</p>
<p>Estimated time left: <b>{eta}</b></p>
<p>Now: {now}</p>
<h3>Training</h3><table><tr><th>run</th><th>status</th><th>epoch</th><th>val acc</th><th>time</th><th>stopped by</th></tr>{training}</table>
<h3>Current log</h3><pre>{html.escape(chr(10).join(data['log_tail']))}</pre>
<h3>Steps</h3><table><tr><th>step</th><th>status</th><th>attempts</th><th>took</th><th>expected</th></tr>{steps}</table>
</body></html>"""


def write_status(data):
    PIPELINE_DIR.mkdir(parents=True, exist_ok=True)
    for path, text in ((STATUS_JSON, json.dumps(data, indent=1)), (STATUS_HTML, render_html(data))):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)


class StatusWriter:
    """Background thread that rewrites the status page every HEARTBEAT_SECONDS while the pipeline runs."""

    def __init__(self, steps, state, profile=None):
        self.steps, self.state, self.profile = steps, state, profile
        self.started = datetime.now().isoformat(timespec="seconds")
        self.current = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.write()
        self._thread.start()

    def set_current(self, step_id=None, attempt=1, attempts=1):
        self.current = None if step_id is None else {
            "id": step_id, "attempt": attempt, "attempts": attempts, "started_at": time.time(), "elapsed_s": 0.0}
        self.write()

    def write(self):
        try:
            if self.current:
                self.current["elapsed_s"] = time.time() - self.current["started_at"]
            write_status(collect(self.steps, self.state, self.current, self.started, self.profile))
        except Exception:                      # the status page must never break the pipeline
            pass

    def _loop(self):
        while not self._stop.wait(HEARTBEAT_SECONDS):
            self.write()

    def stop(self):
        self._stop.set()
        self.set_current(None)


def main():
    parser = argparse.ArgumentParser(description="Show or serve the status of the overnight pipeline.")
    parser.add_argument("--watch", action="store_true", help="Refresh the printout every 10 s (Ctrl+C to stop).")
    parser.add_argument("--serve", action="store_true", help="Serve results/pipeline over HTTP.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.serve:
        import functools
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

        PIPELINE_DIR.mkdir(parents=True, exist_ok=True)
        handler = functools.partial(SimpleHTTPRequestHandler, directory=str(PIPELINE_DIR))
        print(f"Serving {PIPELINE_DIR} at http://{args.host}:{args.port}/status.html (Ctrl+C to stop)")
        if args.host != "127.0.0.1":
            print("[WARNING] reachable from the network without a password: use it only on a network you trust.")
        ThreadingHTTPServer((args.host, args.port), handler).serve_forever()
        return 0

    from src.pipeline.run_all import PipelineState, STATE_PATH, build_steps
    from src.utils.config import load_yaml
    from src.utils.paths import CONFIGS_DIR
    from argparse import Namespace

    cfg = load_yaml(CONFIGS_DIR / "pipeline.yaml")

    def show():
        state = PipelineState(STATE_PATH)
        steps = build_steps(cfg, state, Namespace(download=False, extend_hours=0.0, models="all"))
        current, alive = None, False
        try:
            saved = json.loads(STATUS_JSON.read_text(encoding="utf-8"))
            current = saved.get("current")
            alive = (datetime.now() - datetime.fromisoformat(saved["updated"])).total_seconds() < 3 * HEARTBEAT_SECONDS
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            pass
        data = collect(steps, state, current if alive else None, None, None)
        print(render_text(data))
        print("Pipeline process:", "running" if alive else "not running (finished, stopped or interrupted)")

    try:
        show()
        while args.watch:
            time.sleep(10)
            print("\n" + "-" * 70)
            show()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

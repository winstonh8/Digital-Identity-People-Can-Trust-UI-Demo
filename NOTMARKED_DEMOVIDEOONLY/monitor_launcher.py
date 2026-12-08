#!/usr/bin/env python3
"""Launch the project with the step-by-step monitor (NotMarkedIgnore).

    python3 NotMarkedIgnore/monitor_launcher.py        macOS / Linux
    py NotMarkedIgnore\\monitor_launcher.py             Windows

Works like full_startup.py (same setup, same demo), except the Flask API runs
inside monitored_api.py, which explains every step the backend takes:
  - live in the terminal,
  - live in the browser (the step viewer opens automatically),
  - in a log file kept in NotMarkedIgnore/run_logs/.

The setup steps are reused from full_startup.py without changing it.
Options: --local  --viewer-port N  --no-browser   (see --help)
"""

import argparse
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN_LOGS = HERE / "run_logs"
sys.path.insert(0, str(ROOT))

import full_startup as fs  # noqa: E402  (the project's launcher, used read-only)

fs.LOG_DIR = RUN_LOGS  # setup logs go to NotMarkedIgnore/run_logs/, not the project's logs/


def start_monitored_api(services, python, host, port, viewer_port, log_file):
    """Start monitored_api.py with its output shown live in this terminal."""
    kwargs = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if fs.IS_WINDOWS
              else {"start_new_session": True})
    command = [str(python), str(HERE / "monitored_api.py"), "--host", host, "--port", str(port),
               "--viewer-port", str(viewer_port), "--log-file", str(log_file)]
    proc = subprocess.Popen(command, cwd=str(ROOT), env=fs.child_env(), stdin=subprocess.DEVNULL,
                            **kwargs)
    # Services.stop_all() closes a log handle per process; this one prints to the terminal.
    services.procs.append(("monitored api", proc, open(os.devnull, "w")))
    return proc


def fl_port():
    """FL_SERVER_PORT from modelVF/configs.py (5433 if it cannot be read)."""
    try:
        text = (ROOT / "modelVF" / "configs.py").read_text(encoding="utf-8")
        match = re.search(r"^FL_SERVER_PORT\s*=\s*(\d+)", text, re.M)
        return int(match.group(1)) if match else 5433
    except OSError:
        return 5433


def start_fl_server(services, python):
    """Start the population FL server, reuse one already running, or go on without it.

    FL is optional: without it the API uses the built-in comparison players.
    """
    fs.say("Starting population FL server")
    port = fl_port()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/fl/model", timeout=2) as resp:
            if resp.status == 200 and b"population" in resp.read():
                fs.ok(f"Population FL server already running on port {port}; reusing it")
                return
    except (OSError, ValueError):
        pass
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            fs.warn(f"Port {port} is used by another program, so the FL server can't start. "
                    "Continuing without it: the API uses the built-in comparison players.")
            return
    except OSError:
        pass  # port is free

    fl_script = ROOT / "modelVF" / "federated_learning" / "population_fl_server.py"
    if not fl_script.is_file():
        fs.warn("population_fl_server.py not found; continuing without the FL server.")
        return
    fl_log = RUN_LOGS / "population_fl.log"
    fl = services.start("population_fl", [python, str(fl_script)], fl_log)
    for _ in range(50):  # up to 10 s for it to answer or fail
        if fl.poll() is not None:
            fs.warn(f"The FL server exited during start-up (see {fl_log}). Continuing without "
                    f"it: the API uses the built-in comparison players.\n{fs.tail(fl_log)}")
            return
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/fl/model", timeout=1):
                fs.ok(f"Population FL server running ({fl_log})")
                return
        except (OSError, ValueError):
            time.sleep(0.2)
    fs.warn(f"The FL server has not answered yet (see {fl_log}). Continuing; the API uses the "
            "built-in comparison players until it does.")


def wait_until_ready(proc, port, viewer_port, seconds=90):
    """Wait for the viewer page and the API port, without sending the API any request."""
    for _ in range(seconds):
        if proc.poll() is not None:
            fs.die("The monitored API exited during start-up - see the messages above.")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{viewer_port}/steps?after=0", timeout=2):
                pass
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                return
        except OSError:
            time.sleep(1)
    fs.die(f"The monitored API did not start within {seconds} s.")


def main():
    parser = argparse.ArgumentParser(description="Launch the project with the step-by-step monitor.")
    parser.add_argument("--local", action="store_true",
                        help="listen on this computer only (no phone scanning)")
    parser.add_argument("--viewer-port", type=int, default=5051,
                        help="port of the live step viewer (default 5051)")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open the step viewer automatically")
    args = parser.parse_args()
    host = "127.0.0.1" if args.local else "0.0.0.0"
    RUN_LOGS.mkdir(exist_ok=True)
    log_file = RUN_LOGS / f"steps_{datetime.now():%Y-%m-%d_%H-%M-%S}.log"

    def _interrupt(_signum, _frame):
        raise KeyboardInterrupt
    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _interrupt)

    fs.say("Setting up (same checks as full_startup.py)")
    fs.check_python_version()
    npm = fs.check_node()
    python = fs.ensure_venv()
    port = fs.read_app_port(python)
    if not (fs.FRONTEND / "node_modules").is_dir():
        fs.install_frontend(npm)
    fs.check_population(python)

    services = fs.Services()
    try:
        start_fl_server(services, python)

        fs.say(f"Starting the monitored Flask API on {host}:{port}")
        print("    Every step the backend takes is printed below as it happens.\n", flush=True)
        api = start_monitored_api(services, python, host, port, args.viewer_port, log_file)
        wait_until_ready(api, port, args.viewer_port)

        ui_log = RUN_LOGS / "frontend.log"
        ui = services.start("frontend", [npm, "run", "dev", "--", "--host", host], ui_log,
                            cwd=fs.FRONTEND)
        ui_url = fs.wait_for_ui(ui, ui_log)

        viewer_url = f"http://127.0.0.1:{args.viewer_port}/"
        ip = None if args.local else fs.lan_ip()
        ui_port = ui_url.rstrip("/").rsplit(":", 1)[-1]
        demo_url = f"http://{ip}:{ui_port}/" if ip and ui_port.isdigit() else ui_url
        print(f"\n    \033[1mDemo (open this)   {demo_url}\033[0m")
        print(f"    \033[1mStep viewer        {viewer_url}\033[0m   (this computer only)")
        print(f"    Step log file      {log_file}")
        print("\n    Use the demo; each step appears here and in the viewer. Ctrl+C stops everything.\n",
              flush=True)
        if not args.no_browser:
            webbrowser.open(viewer_url)

        while True:
            time.sleep(1)
            if api.poll() is not None:
                fs.die("The monitored API stopped unexpectedly - see the messages above.")
            if ui.poll() is not None:
                fs.die(f"Demo UI stopped unexpectedly - see {ui_log}\n{fs.tail(ui_log)}")
    except KeyboardInterrupt:
        print()
    finally:
        services.stop_all()
        print(f"    The full step log is saved in {log_file}", flush=True)


if __name__ == "__main__":
    main()

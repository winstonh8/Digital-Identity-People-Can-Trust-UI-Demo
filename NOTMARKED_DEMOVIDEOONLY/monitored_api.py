"""Run the project's Flask API and explain every step it takes (NotMarkedIgnore).

Started by monitor_launcher.py; it can also run on its own:
    .venv/bin/python NotMarkedIgnore/monitored_api.py --port 5050

It imports app.py exactly as it is and attaches listeners to it at run time:
Flask's before/after-request hooks, plus thin wrappers around the functions
app.py calls (barcode reader, credential signer, model, wipes). Each wrapper
calls the original and returns its result unchanged; it only adds a step to the
log. No project file is modified.

The log goes to NotMarkedIgnore/run_logs/, to the terminal, and to a live
viewer page served on this computer only (127.0.0.1).
"""

import argparse
import functools
import hashlib
import json
import logging
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (str(ROOT), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from step_log import StepLog, short  # noqa: E402

SCAN_RESULTS = {
    "not_found": "No readable barcode was found in the photo (blurry, too far away, or the front "
                 "of the card).",
    "wrong_barcode": "A barcode was read, but it is not the PDF417 barcode on the back of a "
                     "driver's licence.",
    "unsupported": "A PDF417 barcode was read, but it has no date of birth in the AAMVA format "
                   "the server understands.",
}


def wrap(owner, name, after):
    """Replace ``owner.name`` with a version that calls the original, then ``after``.

    ``after(result, args, kwargs)`` only logs; the original's result is returned
    unchanged, and a mistake in the monitor can never break the backend.
    """
    original = getattr(owner, name)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        result = original(*args, **kwargs)
        try:
            after(result, args, kwargs)
        except Exception as exc:  # the monitor must never change what the API does
            print(f"[monitor] could not log {name}: {exc}", file=sys.stderr)
        return result

    setattr(owner, name, wrapper)


# --------------------------------------------------------------- start-up
def listen_to_startup(log):
    """Wrap what app.py does when it is imported: load the key and the population."""
    from modelVF.inference import owner_profile
    from zkp import zkp_util

    def key_loaded(keys, _args, _kwargs):
        public_pem = keys[1] if isinstance(keys[1], bytes) else str(keys[1]).encode()
        log.add("server", "Signing key loaded", details=[
            f"Public key fingerprint (SHA-256): {hashlib.sha256(public_pem).hexdigest()[:16]}"])

    def population_loaded(population, args, _kwargs):
        log.add("server", f"Behaviour model's comparison players loaded ({len(population)})")

    wrap(zkp_util, "load_or_create_issuer_key", key_loaded)
    wrap(owner_profile, "load_population", population_loaded)


# --------------------------------------------------------------- inside requests
def listen_to_functions(log, backend):
    """Wrap the functions app.py calls while it handles a request."""
    from flask import g, has_request_context, request
    from modelVF.inference import owner_profile
    from zkp import user_identaty_util, zkp_util

    def verification_ref():
        if has_request_context() and request.view_args and request.view_args.get("session_id"):
            return f"check {short(request.view_args['session_id'])}"
        return None

    # Barcode reader: wrap by hand so the "started" step comes before the result.
    original_extract = user_identaty_util.extract_identity_from_image

    @functools.wraps(original_extract)
    def extract(image_bytes):
        ref = verification_ref()
        if has_request_context():
            g.monitor_scanned = True  # the reader logs its own errors
        log.add("verify", "Reading the licence barcode", ref=ref)
        try:
            result = original_extract(image_bytes)
        except Exception as exc:
            log.add("rejected", "Photo could not be processed", details=[str(exc)], ref=ref)
            raise
        status = result.get("status") if isinstance(result, dict) else None
        if status == "supported":
            log.add("verify", "Barcode read: date of birth found", ref=ref)
        else:
            log.add("rejected", "Barcode not usable", details=[
                SCAN_RESULTS.get(status, f"Scanner result: {status}")], ref=ref)
        return result

    user_identaty_util.extract_identity_from_image = extract

    def photo_wiped(_result, _args, _kwargs):
        log.add("wipe", "Photo erased from memory", ref=verification_ref())

    def credential_made(proof, _args, _kwargs):
        ref = verification_ref()
        if proof is None:
            log.add("credential", "Under 19: no credential issued", ref=ref)
            return
        details = []
        if isinstance(proof, dict):
            claims = [k for k in proof.get("credentialSubject", {}) if k != "id"]
            details = [f"Claims inside: {', '.join(claims) or 'none'}",
                       f"Expires: {proof.get('expirationDate', 'no expiry')}"]
        log.add("credential", "Signed a \"19+\" credential", details=details, ref=ref)

    def credential_rechecked(valid, args, _kwargs):
        verification = args[0] if args else {}
        body = (request.get_json(silent=True, force=True) or {}) if has_request_context() else {}
        ref = f"check {short(body.get('verification_session_id'))}"
        if valid:
            log.add("credential", "Credential re-checked: still valid", details=[
                    f"Play sessions already opened from this age check: "
                     f"{verification.get('starts', 0)} (limit {backend.MAX_STARTS_PER_VERIFICATION})"],
                    ref=ref)
        else:
            log.add("rejected", "Credential failed the re-check", ref=ref)

    def session_wiped(_result, args, _kwargs):
        if not has_request_context():
            return
        if request.endpoint == "end_session":
            return  # explained after the request, once the reason and FL result are known
        else:
            body = request.get_json(silent=True, force=True) or {}
            log.add("wipe", "Older play session replaced and wiped",
                    ref=f"check {short(body.get('verification_session_id'))}")

    def verification_retired(_result, args, _kwargs):
        ref = f"check {short((args[0] or {}).get('verification_id'))}" if args else None
        if has_request_context():
            g.monitor_retired = ref  # logged after the stop step, in request order
        else:
            log_retired(log, ref)

    def profile_built(profile, args, _kwargs):
        rounds = args[0] if args else []
        measured = sum(len(r) for r in rounds)
        details = [f"Built from {len(rounds)} rounds, {measured} measurements"]
        log.add("model", "Learning finished: this player's profile is built", details=details,
                ref=action_ref())

    original_for_owner = owner_profile.OwnerSession.__dict__["for_owner"].__func__

    def for_owner(cls, profile, population, threshold=None):
        result = original_for_owner(cls, profile, population, threshold)
        try:
            log.add("model", "Monitoring switched on", details=[
                f"Comparison players: {len(population)}",
                f"Score limit: {result.threshold:.2f}"], ref=action_ref())
        except Exception as exc:
            print(f"[monitor] could not log for_owner: {exc}", file=sys.stderr)
        return result

    def action_ref():
        if not has_request_context():
            return None
        body = request.get_json(silent=True, force=True) or {}
        return f"session {short(body.get('user_id'))}"

    wrap(backend, "_wipe_upload", photo_wiped)
    wrap(zkp_util, "create_zkp", credential_made)
    wrap(backend, "_credential_is_valid", credential_rechecked)
    wrap(backend, "_wipe_session", session_wiped)
    wrap(backend, "_retire_verification", verification_retired)
    wrap(owner_profile, "build_profile", profile_built)
    owner_profile.OwnerSession.for_owner = classmethod(for_owner)


def log_retired(log, ref):
    log.add("wipe", "Age check retired", ref=ref)


# --------------------------------------------------------------- request hooks
def describe_action(body):
    if "bet" in body:
        return "Bet placed"
    target = str(body.get("target", "?"))
    return f"Click on {target}"


def listen_to_requests(log, backend):
    from flask import g, request

    last_status = {}     # verification id -> last status the casino page was told
    explained = set()    # play sessions whose first message was explained in full

    @backend.app.before_request
    def before():
        try:
            if request.endpoint == "upload_verification_document":
                size = max(1, round((request.content_length or 0) / 1024))
                log.add("verify", "Licence photo received from the phone", details=[
                    f"Size: about {size} KB"],
                        ref=f"check {short(request.view_args.get('session_id'))}")
            elif request.endpoint == "start_session":
                body = request.get_json(silent=True, force=True) or {}
                log.add("session", "Game page asked to start playing",
                        ref=f"check {short(body.get('verification_session_id'))}")
        except Exception as exc:
            print(f"[monitor] could not log request start: {exc}", file=sys.stderr)

    browser_sessions = set()  # play sessions told to report to this monitor
    latest_session = {}       # age check id -> its newest play session
    replaced = set()          # play sessions wiped because a newer one replaced them
    REPORT_URL = "/api/_monitor/browser"

    @backend.app.route(REPORT_URL, methods=["POST"])
    def browser_report():
        """Progress and scores from the browser's behaviour model (monitor runs only)."""
        body = request.get_json(silent=True, force=True) or {}
        if body.get("user_id") in browser_sessions:
            try:
                explain_browser(log, body)
            except Exception as exc:
                print(f"[monitor] could not explain browser report: {exc}", file=sys.stderr)
        return "", 204

    @backend.app.after_request
    def after(response):
        try:
            if (request.endpoint == "start_session" and response.status_code == 200
                    and response.is_json):
                reply = response.get_json(silent=True) or {}
                body = request.get_json(silent=True, force=True) or {}
                check = body.get("verification_session_id")
                if latest_session.get(check):
                    replaced.add(latest_session[check])
                latest_session[check] = reply.get("user_id")
                if "population" in reply:  # signed-in: the model runs in the browser
                    browser_sessions.add(reply.get("user_id"))
                    reply["monitor_report_url"] = REPORT_URL
                    response.set_data(json.dumps(reply))
            explain(response)
        except Exception as exc:
            print(f"[monitor] could not explain {request.path}: {exc}", file=sys.stderr)
        return response

    def explain(response):
        endpoint, code = request.endpoint, response.status_code
        reply = response.get_json(silent=True) or {}

        if endpoint == "create_verification_session" and code == 201:
            sid = reply.get("session_id")
            last_status[sid] = "waiting_for_photo"
            log.add("verify", "New age check started", details=[
                f"Expires in {int(reply.get('expires_in', 0)) // 60} minutes"], ref=f"check {short(sid)}")

        elif endpoint == "get_verification_session":
            sid = request.view_args.get("session_id")
            status = reply.get("status") if code == 200 else "gone"
            if last_status.get(sid) == status:
                return  # the page polls every few seconds; only changes are logged
            last_status[sid] = status
            ref = f"check {short(sid)}"
            if status == "verified":
                log.add("credential", "Casino page received the \"19+\" credential", ref=ref)
            elif status == "underage":
                log.add("credential", "Casino page told: under 19", ref=ref)
            elif status == "gone":
                log.add("rejected", "Age check expired or retired", ref=ref)
            elif status in ("scan_failed", "wrong_barcode", "unsupported"):
                log.add("rejected", "Casino page told the scan failed",
                        details=[reply.get("error")] if reply.get("error") else [], ref=ref)
            else:
                log.add("verify", f"Casino page sees: {status}", ref=ref)

        elif endpoint == "upload_verification_document" and code >= 400 and code != 403:
            if not g.get("monitor_scanned"):  # refused before the barcode reader ran
                log.add("rejected", "Photo refused", details=[reply.get("error", f"HTTP {code}")],
                        ref=f"check {short((request.view_args or {}).get('session_id'))}")

        elif endpoint == "start_session":
            if code == 200 and "population" in reply:  # signed-in player: model runs on the device
                uid = reply.get("user_id")
                fl_round = reply.get("fl_round", -1)
                source = (f"federated-learning round {fl_round}" if fl_round >= 0 else
                          "the built-in file (the federated-learning server is not running)")
                log.add("session", "Play session opened (behaviour model runs in the browser)",
                        details=[f"Comparison players from: {source}",
                                 f"Score limit: {reply.get('alert_threshold', 0):.2f}"],
                        ref=f"session {short(uid)}")
            elif code == 200:
                uid = reply.get("user_id")
                log.add("session", "Play session opened", ref=f"session {short(uid)}")
            else:
                log.add("rejected", "Play session refused", details=[
                    f"Reply: {code} {reply.get('error', '')}"])

        elif endpoint == "submit_action":
            explain_action(response, reply, code)

        elif endpoint == "end_session" and code != 200:
            body = request.get_json(silent=True, force=True) or {}
            if body.get("user_id") in replaced:
                # A page reload or React's development-mode double start: the browser ends a
                # session the server already replaced and wiped. Nothing happened; don't log it.
                replaced.discard(body.get("user_id"))
                return
            log.add("rejected", "End request for an unknown session ignored", minor=True)

        elif endpoint == "end_session":
            explain_end(reply)

    def explain_end(reply):
        body = request.get_json(silent=True, force=True) or {}
        ref = f"session {short(body.get('user_id'))}"
        if body.get("reverify") is True:
            log.add("stop", "Browser stopped play: this looks like a different player", ref=ref)
            log.add("wipe", "Play session ended and wiped", ref=ref)
            if g.get("monitor_retired") is not None:
                log_retired(log, g.monitor_retired)
            return

        log.add("wipe", "Play session ended and wiped", ref=ref)
        if "profile" not in body:
            return
        fl = reply.get("federated_update") or {}
        status = fl.get("status")
        details = []
        if status == "buffered_for_population_fl":
            details += [f"Waiting summaries: {fl.get('pending_buffer')} of "
                       f"{fl.get('required_for_round')} needed for the next update",
                       f"Current federated-learning round: {fl.get('fl_round')}"]
        elif status == "aggregated_new_population":
            details += [f"Comparison players updated: now round {fl.get('fl_round')}"]
        elif status == "fl_server_unreachable":
            details += ["Federated-learning server not running: summary dropped"]
        else:
            details += [f"Result: {status}"]
        log.add("model", "Player's profile summary shared for federated learning",
                details=details, ref=ref)

    def explain_action(response, reply, code):
        body = request.get_json(silent=True, force=True) or {}
        uid = body.get("user_id")
        ref = f"session {short(uid)}"
        what = describe_action(body)
        reason = reply.get("reason", "")

        if code == 200:
            if uid not in explained:
                explained.add(uid)
                log.add("action", "First message checked and accepted", ref=ref)
            if reply.get("phase") == "learning":
                session = backend.active_sessions.get(uid) or {}
                rounds = len(session.get("visits") or [])
                measured = session.get("enrolled_measurements", 0)
                log.add("action", f"{what}: accepted, model learning "
                                  f"(round {rounds}, {measured} measurements)", ref=ref, minor=True)
            else:
                threshold = backend.cfg.OWNER_ALERT_THRESHOLD
                log.add("action", f"{what}: accepted, score {reply.get('score', 0):.2f} "
                                  f"(stops above {threshold:g})", ref=ref, minor=True)
        elif "score" in reply:
            log.add("stop", "Play stopped: this looks like a different player", details=[
                f"Score {reply['score']:.2f} (limit {backend.cfg.OWNER_ALERT_THRESHOLD:.2f})",
                f"Last message: {what}"], ref=ref)
            if g.get("monitor_retired") is not None:
                log_retired(log, g.monitor_retired)
        elif reason == "Signature mismatch":
            log.add("rejected", "Message rejected: bad signature", details=[
                f"Message: {what}"], ref=ref)
        elif reason.startswith("Replay"):
            log.add("rejected", "Message rejected: old timestamp", details=[
                f"Message: {what}"], ref=ref)
        elif reason.startswith("Session stopped"):
            log.add("rejected", f"{what}: ignored, session already stopped", ref=ref, minor=True)
        elif reason == "Invalid session":
            log.add("rejected", f"{what}: ignored, no such session", ref=ref, minor=True)
        else:
            log.add("rejected", "Message rejected", details=[reason or f"HTTP {code}"], ref=ref)


# --------------------------------------------------------------- browser reports
KIND_NAMES = {"bet": "Bet placed", "click": "Click"}


def explain_browser(log, body):
    """Turn one report from the browser's behaviour model into a step."""
    ref = f"session {short(body.get('user_id'))}"
    event = body.get("event")
    what = KIND_NAMES.get(body.get("kind"), "Action")
    if event == "start":
        if body.get("hasSavedProfile"):
            log.add("model", "Browser: player's saved profile found, scoring every click and bet",
                    ref=ref)
        else:
            log.add("model", f"Browser: still learning this player "
                             f"({body.get('learningVisits')} of {body.get('visitsNeeded')} visits saved)",
                    details=[f"Bets needed this visit: {body.get('enrollmentBets')}"], ref=ref)
    elif event == "learning":
        log.add("action", f"{what}: measured, learning (bet {body.get('bets')} of "
                          f"{body.get('enrollmentBets')} this visit, {body.get('measurements')} "
                          f"measurements)", ref=ref, minor=True)
    elif event == "visit-profile":
        log.add("model", "Browser: enough play this visit, scoring switched on",
                details=[f"Built from {body.get('bets')} bets, {body.get('measurements')} "
                         f"measurements"], ref=ref)
    elif event == "score":
        log.add("action", f"{what}: score {body.get('score', 0):.2f} "
                          f"(stops above {body.get('threshold', 0):.2f})", ref=ref, minor=True)
    elif event == "alert":
        log.add("stop", f"Browser: score {body.get('score', 0):.2f} passed the limit "
                        f"{body.get('threshold', 0):.2f}",
                details=[f"Last action: {what}"], ref=ref)
    elif event == "finish":
        if body.get("saved"):
            if body.get("profileBuilt"):
                log.add("model", "Browser: player's profile built and saved",
                        ref=ref)
            else:
                log.add("model", f"Browser: visit saved for learning "
                                 f"({body.get('learningVisits')} of {body.get('visitsNeeded')})",
                        details=[f"Measurements saved: {body.get('measurements')}"], ref=ref)
        elif body.get("stopped"):
            log.add("model", "Browser: stopped visit not used for learning", ref=ref, minor=True)
        elif not body.get("hasSavedProfile"):
            log.add("model", f"Browser: visit too short to count for learning "
                             f"({body.get('bets')} of {body.get('enrollmentBets')} bets)",
                    ref=ref, minor=True)


# --------------------------------------------------------------- live viewer
def serve_viewer(log, port):
    """Serve viewer.html and the steps as JSON on 127.0.0.1 only."""
    page = (HERE / "viewer.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self._send(200, "text/html; charset=utf-8", page)
            elif url.path == "/steps":
                after = int((parse_qs(url.query).get("after") or ["0"])[0] or 0)
                body = json.dumps({"log_file": str(log.path), "steps": log.since(after)})
                self._send(200, "application/json", body.encode())
            else:
                self._send(404, "text/plain", b"not found")

        def _send(self, code, kind, data):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass  # keep the terminal for the step log

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()


def main():
    parser = argparse.ArgumentParser(description="Run the API with a step-by-step log.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--viewer-port", type=int, default=5051)
    parser.add_argument("--log-file", default=str(
        HERE / "run_logs" / f"steps_{datetime.now():%Y-%m-%d_%H-%M-%S}.log"))
    args = parser.parse_args()

    log = StepLog(args.log_file)
    serve_viewer(log, args.viewer_port)
    listen_to_startup(log)
    import app as backend  # the project's app.py, unchanged
    listen_to_functions(log, backend)
    listen_to_requests(log, backend)

    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # the step log replaces request lines
    log.add("server", f"API ready on port {args.port}")
    backend.app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()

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

CHANNEL_NAMES = {
    "hold": "how long the mouse button is held down",
    "approach_tile": "time taken to reach a tile",
    "approach_bet-amount": "time taken to reach the bet-amount box",
    "approach_place-bet": "time taken to reach the Place bet button",
    "approach_cash-out": "time taken to reach the Cash out button",
    "approach_play-again": "time taken to reach the Play again button",
    "wager": "bet size as a share of the balance",
}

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
        log.add("server", "Signing key loaded",
                "The server loaded the one key it signs every \"19+\" credential with (ECDSA on "
                "the P-256 curve). Later, the server only accepts credentials that check out "
                "against this exact key. The private half never leaves the server.",
                [f"Public key fingerprint (SHA-256): {hashlib.sha256(public_pem).hexdigest()[:16]}"])

    def population_loaded(population, args, _kwargs):
        log.add("server", "Behaviour model's comparison players loaded",
                f"The model loaded anonymous play-style profiles of {len(population)} other players "
                "(no names or IDs). During play, every click and bet is compared with the current "
                "player and with these players, to tell whether the same person is still playing.",
                [f"File: {args[0] if args else 'default from modelVF/configs.py'}"])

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
        log.add("verify", "Reading the licence barcode",
                "The server looks for the PDF417 barcode on the back of the licence. If the first "
                "try fails, it boosts the contrast, tries four overlapping crops, then a few small "
                "rotations. Only the date-of-birth field is parsed; names are skipped.", ref=ref)
        try:
            result = original_extract(image_bytes)
        except Exception as exc:
            log.add("rejected", "Photo could not be processed", str(exc), ref=ref)
            raise
        status = result.get("status") if isinstance(result, dict) else None
        if status == "supported":
            log.add("verify", "Barcode read: date of birth found",
                    "The AAMVA date-of-birth field was found. The date is used for one age "
                    "calculation in the next steps and is not written to this log.", ref=ref)
        else:
            log.add("rejected", "Barcode not usable",
                    SCAN_RESULTS.get(status, f"Scanner result: {status}"),
                    ["The phone will ask the player to try again."], ref=ref)
        return result

    user_identaty_util.extract_identity_from_image = extract

    def photo_wiped(_result, _args, _kwargs):
        log.add("wipe", "Photo erased from memory",
                "The photo's bytes were overwritten with zeros and released. The photo was only "
                "ever held in RAM; it was never written to disk.", ref=verification_ref())

    def credential_made(proof, _args, _kwargs):
        ref = verification_ref()
        if proof is None:
            log.add("credential", "Under 19: no credential issued",
                    "The server worked out the age from the birth date and it is under 19 (or the "
                    "date was not valid). No credential is made, and the casino page will be told "
                    "\"underage\". The birth date is discarded now.", ref=ref)
            return
        details = []
        if isinstance(proof, dict):
            claims = [k for k in proof.get("credentialSubject", {}) if k != "id"]
            details = [f"Credential type: {', '.join(proof.get('type', []))}",
                       f"Claims inside: {', '.join(claims) or 'none'} (nothing else about the player)",
                       f"Expires: {proof.get('expirationDate', 'no expiry')}",
                       f"Signature type: {proof.get('proof', {}).get('type', 'unknown')}"]
        log.add("credential", "Signed a \"19+\" credential",
                "The age is 19 or more, so the server signed a W3C Verifiable Credential with its "
                "ECDSA P-256 key. It says only \"over 19\": no name, photo or birth date, and a "
                "random ID that is different every time. The birth date is discarded right after "
                "this step.", details, ref=ref)

    def credential_rechecked(valid, args, _kwargs):
        verification = args[0] if args else {}
        body = (request.get_json(silent=True, force=True) or {}) if has_request_context() else {}
        ref = f"check {short(body.get('verification_session_id'))}"
        if valid:
            log.add("credential", "Credential re-checked: still valid",
                    "Before opening play, the server checked the credential's signature again "
                    "against its own pinned key, and checked that it has not expired. A copied or "
                    "edited credential would fail here.",
                    [f"Play sessions already opened from this age check: "
                     f"{verification.get('starts', 0)} (limit {backend.MAX_STARTS_PER_VERIFICATION})"],
                    ref=ref)
        else:
            log.add("rejected", "Credential failed the re-check",
                    "The credential has expired or does not match the server's key, so no play "
                    "session will be opened. The age check is deleted; the player must scan again.",
                    ref=ref)

    def session_wiped(_result, args, _kwargs):
        if not has_request_context():
            return
        if request.endpoint == "end_session":
            body = request.get_json(silent=True, force=True) or {}
            log.add("wipe", "Play session ended and wiped",
                    "The game page closed the session. Everything the server held for it is "
                    "deleted from memory: the private key, the learning data and the player's "
                    "profile. Nothing about how this person played is kept.",
                    ref=f"session {short(body.get('user_id'))}")
        else:
            body = request.get_json(silent=True, force=True) or {}
            log.add("wipe", "Older play session replaced and wiped",
                    "This age check already had a play session open (usually a page reload). Only "
                    "one may be live at a time, so the old one is deleted from memory.",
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
        details = [f"{CHANNEL_NAMES.get(channel, channel)}: {values[2]} measurements"
                   for channel, values in sorted(profile.items())]
        log.add("model", "Learning finished: this player's profile is built",
                f"The first {len(rounds)} rounds ({measured} measurements) are turned into a "
                "summary of how this player plays: for each kind of measurement, a typical value "
                "and how much it varies. The raw measurements are deleted; only this summary is "
                "kept, in memory, until the session ends.", details, ref=action_ref())

    original_for_owner = owner_profile.OwnerSession.__dict__["for_owner"].__func__

    def for_owner(cls, profile, population, threshold=None):
        result = original_for_owner(cls, profile, population, threshold)
        try:
            log.add("model", "Monitoring switched on",
                    f"From now on every click and bet is scored: is it more likely to come from "
                    f"one of the {len(population)} comparison players than from the player who "
                    f"started? Old evidence fades over time. If the score rises above "
                    f"{result.threshold:g}, play stops.", ref=action_ref())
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
    log.add("wipe", "Age check retired",
            "Because play was stopped, the age check that opened this session is deleted, so it "
            "cannot open another one. The player must scan their licence again.", ref=ref)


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
                log.add("verify", "Licence photo received from the phone",
                        f"The phone scanned the QR code and uploaded a photo of the back of the "
                        f"licence (about {size} KB). It is kept in RAM only, never on disk.",
                        ref=f"check {short(request.view_args.get('session_id'))}")
            elif request.endpoint == "start_session":
                body = request.get_json(silent=True, force=True) or {}
                log.add("session", "Game page asked to start playing",
                        "The casino's game page asks to open a play session, naming the age check "
                        "that produced its \"19+\" credential.",
                        ref=f"check {short(body.get('verification_session_id'))}")
        except Exception as exc:
            print(f"[monitor] could not log request start: {exc}", file=sys.stderr)

    @backend.app.after_request
    def after(response):
        try:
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
            log.add("verify", "New age check started",
                    f"The casino's page asked for an age check. The server made a random one-time "
                    f"ID, which the page shows as a QR code for the phone to scan. It expires in "
                    f"{int(reply.get('expires_in', 0)) // 60} minutes. Nothing about the player "
                    f"is known yet.", ref=f"check {short(sid)}")

        elif endpoint == "get_verification_session":
            sid = request.view_args.get("session_id")
            status = reply.get("status") if code == 200 else "gone"
            if last_status.get(sid) == status:
                return  # the page polls every few seconds; only changes are logged
            last_status[sid] = status
            ref = f"check {short(sid)}"
            if status == "verified":
                log.add("credential", "Casino page received the \"19+\" credential",
                        "The page's status check now returns the signed credential. This is all "
                        "the casino ever learns from the licence: that the player is over 19.",
                        ref=ref)
            elif status == "underage":
                log.add("credential", "Casino page told: under 19",
                        "The page will refuse to start play.", ref=ref)
            elif status == "gone":
                log.add("rejected", "Age check expired or retired",
                        "The page's status check found no age check with this ID (it expired, or "
                        "play was stopped). The page will show a new QR code.", ref=ref)
            elif status in ("scan_failed", "wrong_barcode", "unsupported"):
                log.add("rejected", "Casino page told the scan failed",
                        reply.get("error") or "", ref=ref, minor=False)
            else:
                log.add("verify", f"Casino page sees: {status}",
                        "The page checks every few seconds whether the phone has finished. "
                        "Repeated checks with the same answer are not logged.", ref=ref)

        elif endpoint == "upload_verification_document" and code >= 400 and code != 403:
            if not g.get("monitor_scanned"):  # refused before the barcode reader ran
                log.add("rejected", "Photo refused", reply.get("error", f"HTTP {code}"),
                        ref=f"check {short((request.view_args or {}).get('session_id'))}")

        elif endpoint == "start_session":
            if code == 200:
                uid = reply.get("user_id")
                log.add("session", "Play session opened",
                        f"The server gave the game page a random session ID and a private key for "
                        f"signing its messages (not shown here), plus the \"19+\" credential. The "
                        f"behaviour model starts by learning: the first "
                        f"{backend.ENROLL_VISITS}+ rounds (at least "
                        f"{backend.ENROLL_MIN_MEASUREMENTS} measurements) teach it how this "
                        f"player plays.", ref=f"session {short(uid)}")
            else:
                log.add("rejected", "Play session refused",
                        "No usable age check: it was never verified, expired, was used too many "
                        "times, or was retired after a stop. The player must scan their licence.",
                        [f"Reply: {code} {reply.get('error', '')}"])

        elif endpoint == "submit_action":
            explain_action(response, reply, code)

        elif endpoint == "end_session" and code != 200:
            log.add("rejected", "End request for an unknown session ignored",
                    "The session had already ended or the ID was wrong.", minor=True)

    def explain_action(response, reply, code):
        body = request.get_json(silent=True, force=True) or {}
        uid = body.get("user_id")
        ref = f"session {short(uid)}"
        what = describe_action(body)
        reason = reply.get("reason", "")

        if code == 200:
            if uid not in explained:
                explained.add(uid)
                log.add("action", "First message checked and accepted",
                        "Every click and bet arrives signed with HMAC-SHA256 using the session's "
                        "private key, plus a timestamp. The server recomputes the signature and "
                        "checks the timestamp is newer than the last one, so changed, forged or "
                        "replayed messages are rejected. This one passed both checks.", ref=ref)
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
            log.add("stop", "Play stopped: this looks like a different player",
                    f"The model's score reached {reply['score']:.2f}, above the limit of "
                    f"{backend.cfg.OWNER_ALERT_THRESHOLD:g}: the recent clicks and bets match one "
                    f"of the comparison players much better than the player who started. Play is "
                    f"paused and the player must scan their licence again. Nobody is banned.",
                    [f"Last message: {what}", f"Told the game page: {reason}"], ref=ref)
            if g.get("monitor_retired") is not None:
                log_retired(log, g.monitor_retired)
        elif reason == "Signature mismatch":
            log.add("rejected", "Message rejected: bad signature",
                    "The HMAC signature did not match the message, so it was changed on the way or "
                    "not made with this session's key.", [f"Message: {what}"], ref=ref)
        elif reason.startswith("Replay"):
            log.add("rejected", "Message rejected: old timestamp",
                    "Its timestamp is not newer than the previous message, which is what a "
                    "replayed (copied and resent) message looks like.", [f"Message: {what}"], ref=ref)
        elif reason.startswith("Session stopped"):
            log.add("rejected", f"{what}: ignored, session already stopped", ref=ref, minor=True)
        elif reason == "Invalid session":
            log.add("rejected", f"{what}: ignored, no such session", ref=ref, minor=True)
        else:
            log.add("rejected", "Message rejected", reason or f"HTTP {code}", ref=ref)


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
    log.add("server", "API ready",
            f"The Flask API is listening on port {args.port}. It keeps everything in memory: "
            f"no database, and nothing is saved when it stops.",
            [f"Live view of this log: http://127.0.0.1:{args.viewer_port}/",
             f"Log file: {log.path}"])
    backend.app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()

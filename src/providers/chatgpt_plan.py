"""ChatGPT plan authorization for the local bench. Tokens stay out of run artifacts."""

import base64
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser


ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
TOKEN_URL = ISSUER + "/api/accounts/oauth/token"
PLAN_SCOPE = "chatgpt.tokens.use.direct"


class PlanError(Exception):
    pass


class InvalidGrant(PlanError):
    pass


class StreamDisconnected(PlanError):
    pass


class RetryableResponseError(PlanError):
    pass


def read_stream(response):
    """Consume SSE through the terminal event, including providers that stream items separately."""
    lines, items = [], []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
        elif line == "" and lines:
            body, lines = "\n".join(lines), []
            if body == "[DONE]":
                break
            event = json.loads(body)
            kind = event["type"]
            if kind in ("response.output_item.added", "response.output_item.done"):
                item = event["item"]
                if item.get("type") not in ("reasoning", "message"):
                    raise PlanError("Subscription returned a forbidden tool or output item.")
                if kind == "response.output_item.done":
                    items.append(item)
            if kind in ("error", "response.failed", "response.incomplete"):
                detail = event.get("response") or {}
                error = detail.get("error") or detail.get("incomplete_details") or event.get("error") or event
                if not isinstance(error, dict):
                    error = {"message": str(error)}
                code = error.get("code") or error.get("reason")
                if not code and error.get("type") not in (None, kind, "error"):
                    code = error["type"]
                message = error.get("message") or event.get("message")
                description = f"Subscription response failed ({code or kind})."
                if isinstance(message, str) and message.strip():
                    description += " " + " ".join(message.split())
                retryable = code in ("server_error", "internal_server_error", "service_unavailable",
                                     "overloaded_error", "timeout")
                unspecified = kind == "error" and code in (None, "error") and not message
                if kind != "response.incomplete" and (retryable or unspecified):
                    raise RetryableResponseError(description)
                raise PlanError(description)
            if kind == "response.completed":
                result = event["response"]
                if not result.get("output"):
                    result["output"] = items
                return result
    raise StreamDisconnected("Subscription stream ended before response.completed.")


class PlanSession:
    def __init__(self, http):
        self.http = http
        self.directory = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "20-q-pro-bench"

    def _save(self, name, data):
        with tempfile.NamedTemporaryFile("w", dir=self.directory, delete=False) as f:
            path = Path(f.name)
            try:
                json.dump(data, f)
                f.flush()
                os.fsync(f.fileno())
                os.replace(path, self.directory / name)
            finally:
                path.unlink(missing_ok=True)

    def _load(self, name):
        try:
            return json.loads((self.directory / name).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def _exchange(self, grant):
        data = urllib.parse.urlencode(dict(grant, resource=RESOURCE)).encode()
        request = urllib.request.Request(TOKEN_URL, data=data)
        try:
            with self.http.open(request, timeout=30) as response:
                tokens = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 401):
                try:
                    detail = json.loads(exc.read(4096))
                except (ValueError, UnicodeError):
                    detail = {}
                if isinstance(detail, dict) and detail.get("error") == "invalid_grant":
                    raise InvalidGrant("The ChatGPT grant expired or was revoked.") from None
            raise PlanError("ChatGPT authorization grant failed (HTTP %d)." % exc.code) from None
        if not tokens.get("access_token") or tokens.get("token_type", "").lower() != "bearer":
            raise PlanError("ChatGPT did not issue a bearer access token.")
        return tokens

    def _sign_in(self, host, existing):
        try:
            import jwt
        except ImportError:
            raise PlanError("To enable subscription sign-in, run: uv run bench.py --chatgpt-plan") from None
        state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
        callback = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass  # Callback query strings contain one-time authorization codes.

            def do_GET(self):
                parts = urllib.parse.urlsplit(self.path)
                query = urllib.parse.parse_qs(parts.query)
                if (parts.path != "/auth/callback" or len(query.get("state", [])) != 1
                        or not hmac.compare_digest(query["state"][0].encode(), state.encode())):
                    self.send_error(400)
                    return
                if any(len(values) != 1 for values in query.values()):
                    self.send_error(400)
                    return
                callback.update({key: values[0] for key, values in query.items()})
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"You can return to 20 Q Pro Bench in your terminal.")

        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            redirect = "http://127.0.0.1:%d/auth/callback" % server.server_port
            params = dict(client_id=existing.get("client_id", "dynamic_agent_client"),
                          ext_agent_host_id=host, response_type="code", redirect_uri=redirect,
                          scope="openid profile email offline_access resource.invoke " + PLAN_SCOPE,
                          resource=RESOURCE, state=state, nonce=nonce, code_challenge=challenge,
                          code_challenge_method="S256")
            if not existing:
                params["agent_name_hint"] = "20 Q Pro Bench"
            url = ISSUER + "/api/accounts/authorize?" + urllib.parse.urlencode(params)
            print("Continue with ChatGPT in your browser to use your plan for 20 Q Pro Bench.", flush=True)
            if not webbrowser.open(url):
                print("Open this sign-in link in a browser on this computer:\n" + url, flush=True)
            deadline = time.monotonic() + 300
            while not callback and time.monotonic() < deadline:
                server.timeout = max(0, deadline - time.monotonic())
                server.handle_request()
        if not callback or callback.get("error") or not callback.get("code"):
            raise PlanError("ChatGPT sign-in timed out or was declined.")
        client = callback.get("client_id", existing.get("client_id"))
        if not client or client == "dynamic_agent_client" or (existing and client != existing["client_id"]):
            raise PlanError("ChatGPT returned an unexpected client registration.")
        tokens = self._exchange(dict(grant_type="authorization_code", code=callback["code"],
                                     client_id=client, code_verifier=verifier, redirect_uri=redirect))
        # Only use signing keys from the OpenAI issuer. Never follow a token-supplied URL.
        with self.http.open(ISSUER + "/.well-known/jwks.json", timeout=30) as response:
            keys = json.load(response)
        try:
            id_token = tokens["id_token"]
            kid = jwt.get_unverified_header(id_token)["kid"]
            key = next(key for key in keys["keys"] if key.get("kid") == kid and key["kty"] == "RSA")
            claims = jwt.decode(id_token, jwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(key)),
                                algorithms=["RS256"], audience=client, issuer=ISSUER,
                                options={"require": ["sub", "exp", "iss", "aud", "nonce"]})
            if claims["nonce"] != nonce or (existing and claims["sub"] != existing["subject"]):
                raise PlanError("ChatGPT sign-in identity or nonce did not match.")
        except (jwt.PyJWTError, KeyError, StopIteration, ValueError) as exc:
            raise PlanError("Could not validate the ChatGPT sign-in identity.") from exc
        return dict(client_id=client, subject=claims["sub"]), tokens

    def access_token(self):
        try:
            import fcntl
        except ImportError:
            raise PlanError("The subscription sign-in currently requires macOS or Linux.") from None
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Serialize interactive registration and refresh-token rotation across benchmark processes.
        with (self.directory / "session.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            session = self._load("session.json")
            if session.get("expires_at", 0) > time.time() + 90 and PLAN_SCOPE in session.get("scopes", []):
                return session["access_token"]
            tokens = None
            if session.get("refresh_token"):
                try:
                    tokens = self._exchange(dict(grant_type="refresh_token", client_id=session["client_id"],
                                                 refresh_token=session["refresh_token"]))
                except InvalidGrant:
                    pass  # Reauthorize the registered account with a fresh browser flow.
            if tokens is None:
                host = self._load("host.json")
                if not host:
                    host = {"id": "urn:uuid:" + str(uuid.uuid4())}
                    self._save("host.json", host)
                session, tokens = self._sign_in(host["id"], session)
            scopes = tokens["scope"].split() if "scope" in tokens else session.get("scopes", [])
            if PLAN_SCOPE not in scopes:
                raise PlanError("Enable ChatGPT plan usage for 20 Q Pro Bench in ChatGPT Settings.")
            session.update(access_token=tokens["access_token"], scopes=scopes,
                           refresh_token=tokens.get("refresh_token", session.get("refresh_token")),
                           expires_at=time.time() + int(tokens["expires_in"]))
            self._save("session.json", session)
            return session["access_token"]

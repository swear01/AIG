"""Minimal client for the Colab API (v1beta): create, list and delete runtimes, and start a
program on one through its Jupyter server. Never logs a token.
"""
import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

API = "https://colaboratory.googleapis.com/v1beta/"
TOKEN_URL = "https://oauth2.googleapis.com/token"


class ColabError(Exception):
    """A request failed; `reason` is the API's machine-readable reason, if it gave one."""

    def __init__(self, message, reason=""):
        super().__init__(message)
        self.reason = reason


def _error_text(status, body):
    try:
        error = json.loads(body)["error"]
    except (ValueError, KeyError, TypeError):
        return f"HTTP {status}", ""
    if not isinstance(error, dict):  # the token endpoint: {"error": "invalid_grant"}
        return f"HTTP {status}: {error}", str(error)
    return f"HTTP {status}: {error.get('message', '')}", _reason(error)


def _reason(error):
    for detail in error.get("details", []):
        if detail.get("reason"):
            return detail["reason"]
    return str(error.get("status", ""))


def _send(request, timeout):
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        raise ColabError(*_error_text(error.code, error.read())) from None
    except OSError as error:  # includes URLError and timeouts
        raise ColabError(f"network error: {type(error).__name__}") from None
    try:
        return json.loads(body) if body.strip() else {}
    except ValueError:
        raise ColabError("the response is not JSON") from None


class Client:
    def __init__(self, credentials_file, quota_project):
        with open(credentials_file, encoding="utf-8") as f:
            self._credentials = json.load(f)
        self._project = quota_project
        self._token = ""
        self._expires = 0.0

    def _access_token(self):
        if time.time() > self._expires - 120:
            c = self._credentials
            data = urllib.parse.urlencode({
                "client_id": c["client_id"], "client_secret": c["client_secret"],
                "refresh_token": c["refresh_token"], "grant_type": "refresh_token"}).encode()
            answer = _send(urllib.request.Request(TOKEN_URL, data), 30)
            self._token = answer["access_token"]
            self._expires = time.time() + answer["expires_in"]
        return self._token

    def _call(self, method, path, params=None, body=None, timeout=60):
        url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
        request = urllib.request.Request(
            url, None if body is None else json.dumps(body).encode(), method=method, headers={
                "Authorization": "Bearer " + self._access_token(),
                "X-Goog-User-Project": self._project, "Content-Type": "application/json"})
        return _send(request, timeout)

    def names(self):
        """Ids of the runtimes that exist now. Raises when that is unknown."""
        return [r["name"].removeprefix("runtimes/")
                for r in self._call("GET", "runtimes").get("runtimes", [])]

    def create(self, name, accelerator, deadline=180):
        """Creates runtime `name` and waits until it is ready. After an error the runtime can
        still appear later, so the caller deletes it in every case."""
        spec = {"variant": "VARIANT_GPU" if accelerator else "VARIANT_CPU",
                "accelerator": accelerator or "NONE", "shape": "SHAPE_STANDARD"}
        end = time.time() + deadline
        operation = self._call("POST", "runtimes", {"runtimeId": name, "requestId": str(uuid.uuid4())},
                               {"runtimeSpec": spec})
        while not operation.get("done"):
            if time.time() > end:
                raise ColabError("the runtime was not ready in time", "TIMEOUT")
            operation = self._call("GET", operation["name"] + ":wait", {"timeout": "30s"})
        if "error" in operation:
            error = operation["error"]
            raise ColabError(error.get("message", "refused"), _reason(error))

    def delete(self, name):
        """Asks for deletion. A runtime that is still being created survives this."""
        self._call("DELETE", "runtimes/" + name, {"allowMissing": "true"})

    def _jupyter(self, name):
        info = self._call("GET", "runtimes/" + name)["connectionInfo"]
        return info["url"].rstrip("/"), info["token"]

    def _contents(self, name, method, path, body=None):
        url, token = self._jupyter(name)
        return _send(urllib.request.Request(
            f"{url}/api/contents/{urllib.parse.quote(path)}", body, method=method, headers={
                "X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"}), 60)

    def upload(self, name, path, data):
        self._contents(name, "PUT", path, json.dumps({
            "type": "file", "format": "base64", "content": base64.b64encode(data).decode()}).encode())

    def download(self, name, path):
        """The text of a small file, or None when it cannot be read."""
        try:
            return self._contents(name, "GET", path).get("content")
        except ColabError:
            return None

    def run_python(self, name, code, timeout=60):
        """Runs `code` in a new kernel and returns what it printed."""
        import websocket  # Debian/Ubuntu: python3-websocket. The unit tests do without it.
        url, token = self._jupyter(name)
        headers = {"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"}
        kernel = _send(urllib.request.Request(url + "/api/kernels", b"{}", headers), timeout)["id"]
        session, message = uuid.uuid4().hex, uuid.uuid4().hex
        query = urllib.parse.urlencode({"session_id": session, "colab-runtime-proxy-token": token})
        end = time.time() + timeout
        output = ""
        try:
            socket = websocket.create_connection(
                f"{url.replace('http', 'ws', 1)}/api/kernels/{kernel}/channels?{query}",
                timeout=timeout, header=[f"X-Colab-Runtime-Proxy-Token: {token}"],
                suppress_origin=True)
            try:
                socket.send(json.dumps({
                    "channel": "shell", "parent_header": {}, "metadata": {},
                    "header": {"msg_id": message, "msg_type": "execute_request", "version": "5.3",
                               "username": "ci", "session": session, "date": ""},
                    "content": {"code": code, "silent": False, "store_history": False,
                                "user_expressions": {}, "allow_stdin": False}}))
                while time.time() < end:
                    answer = json.loads(socket.recv())
                    if answer.get("parent_header", {}).get("msg_id") != message:
                        continue
                    content = answer["content"]
                    if answer["msg_type"] == "stream":
                        output += content["text"]
                    elif answer["msg_type"] == "error":
                        raise ColabError(f"{content['ename']} on the runtime")
                    elif answer["msg_type"] == "status" and content["execution_state"] == "idle":
                        return output
            finally:
                socket.close()
        except (websocket.WebSocketException, OSError, ValueError) as error:
            raise ColabError(f"connection lost: {type(error).__name__}", "CONNECTION") from None
        raise ColabError("no answer from the kernel in time", "TIMEOUT")

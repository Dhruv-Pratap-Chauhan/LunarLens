"""
Workspace sign-in: a few named accounts, expiring guest links, signed cookies.

The landing page is public; the workspace (/app) and the API behind it are
not. Accounts live in a JSON file outside the deployed tree (the deploy
mirrors the working copy and would delete it otherwise), named by the
LUNARLENS_AUTH_FILE environment variable:

    {"secret": "<hex>", "guest_epoch": 1,
     "users": {"name": "scrypt$16384$8$1$<salt hex>$<hash hex>"}}

With no file configured, sign-in is off (a local install). A production unit
sets LUNARLENS_REQUIRE_AUTH=1 so a missing or broken file locks the workspace
instead of opening it.

Manage accounts and links on the server:

    python -m server.auth add-user NAME        (prompts for the password)
    python -m server.auth remove-user NAME
    python -m server.auth list
    python -m server.auth guest --hours 48 [--label judges]
    python -m server.auth revoke-guests         (every guest link issued so far stops working)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
import time
from dataclasses import dataclass

COOKIE = "ll_session"
SESSION_SECONDS = 12 * 3600
GUEST_MAX_HOURS = 24 * 14
MIN_PASSWORD = 12
_SCRYPT = (16384, 8, 1)


# ── passwords ───────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    n, r, p = _SCRYPT
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(bytes.fromhex(digest)))
        return hmac.compare_digest(got, bytes.fromhex(digest))
    except (ValueError, TypeError):
        return False


# Spent on unknown names too, so response time does not reveal which names exist.
_DUMMY = hash_password(secrets.token_hex(8))


# ── signed tokens ───────────────────────────────────────────────────────────

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


@dataclass
class Session:
    user: str
    kind: str           # "user" or "guest"
    expires: int

    def public(self) -> dict:
        return {"user": self.user, "kind": self.kind, "expires": self.expires}


class Auth:
    """Accounts, sessions and guest links. `enabled=False` lets every request through."""

    def __init__(self, path: str | None = None, *, required: bool = False, data: dict | None = None):
        self.path = path
        self.required = required
        self._lock = threading.Lock()
        self._fails: dict[str, list[float]] = {}
        self._mtime = None
        self.data = data if data is not None else self._load()

    @classmethod
    def from_env(cls) -> "Auth":
        path = os.environ.get("LUNARLENS_AUTH_FILE") or None
        required = os.environ.get("LUNARLENS_REQUIRE_AUTH") == "1"
        return cls(path, required=required)

    def _load(self) -> dict | None:
        if not self.path:
            return None
        try:
            self._mtime = os.stat(self.path).st_mtime
            with open(self.path) as f:
                data = json.load(f)
            if not isinstance(data.get("secret"), str) or len(data["secret"]) < 32:
                raise ValueError("secret missing")
            bytes.fromhex(data["secret"])
            data.setdefault("users", {})
            data.setdefault("guest_epoch", 1)
            return data
        except (OSError, ValueError) as exc:
            if self.required:
                print(f"[auth] cannot read {self.path}: {exc}; the workspace stays locked", file=sys.stderr)
            return None

    def refresh(self) -> None:
        """Pick up account changes made with the command line, without a restart."""
        if not self.path:
            return
        try:
            mtime = os.stat(self.path).st_mtime
        except OSError:
            mtime = None
        if mtime != self._mtime:
            self.data = self._load()

    @property
    def enabled(self) -> bool:
        return self.data is not None or self.required

    @property
    def usable(self) -> bool:
        return self.data is not None

    def _sign(self, payload: dict) -> str:
        body = _b64(json.dumps(payload, separators=(",", ":")).encode())
        sig = hmac.new(bytes.fromhex(self.data["secret"]), body.encode(), hashlib.sha256).digest()
        return f"{body}.{_b64(sig)}"

    def _unsign(self, token: str) -> dict | None:
        if not self.usable or not token or token.count(".") != 1:
            return None
        body, sig = token.split(".")
        want = hmac.new(bytes.fromhex(self.data["secret"]), body.encode(), hashlib.sha256).digest()
        try:
            if not hmac.compare_digest(want, _unb64(sig)):
                return None
            payload = json.loads(_unb64(body))
        except (ValueError, TypeError):
            return None
        if not isinstance(payload, dict) or payload.get("exp", 0) < time.time():
            return None
        return payload

    # sessions

    def session(self, cookie: str | None) -> Session | None:
        p = self._unsign(cookie or "")
        if not p or p.get("t") != "s":
            return None
        if p.get("k") == "user" and p.get("u") not in self.data["users"]:
            return None                                   # account removed since sign-in
        if p.get("k") == "guest" and p.get("e") != self.data["guest_epoch"]:
            return None                                   # guest links revoked
        return Session(p["u"], p["k"], int(p["exp"]))

    def issue_session(self, user: str, kind: str, expires: int | None = None) -> tuple[str, int]:
        exp = int(min(expires or 1e12, time.time() + SESSION_SECONDS))
        payload = {"t": "s", "u": user, "k": kind, "exp": exp}
        if kind == "guest":
            payload["e"] = self.data["guest_epoch"]
        return self._sign(payload), exp

    # sign-in with a per-address brake on top of nginx's rate limit

    def throttled(self, addr: str) -> bool:
        now = time.time()
        with self._lock:
            recent = [t for t in self._fails.get(addr, []) if now - t < 600]
            self._fails[addr] = recent
            return len(recent) >= 10

    def check_password(self, addr: str, user: str, password: str) -> bool:
        stored = self.data["users"].get(user) if self.usable else None
        ok = verify_password(password, stored or _DUMMY) and stored is not None
        if not ok:
            with self._lock:
                if len(self._fails) > 10000:
                    self._fails.clear()
                self._fails.setdefault(addr, []).append(time.time())
        return ok

    # guest links

    def guest_token(self, hours: float, label: str = "guest") -> tuple[str, int]:
        exp = int(time.time() + min(hours, GUEST_MAX_HOURS) * 3600)
        return self._sign({"t": "g", "l": label[:40], "e": self.data["guest_epoch"], "exp": exp}), exp

    def redeem_guest(self, token: str) -> Session | None:
        p = self._unsign(token)
        if not p or p.get("t") != "g" or p.get("e") != self.data["guest_epoch"]:
            return None
        return Session(f"guest:{p.get('l', 'guest')}", "guest", int(p["exp"]))


# ── command line ────────────────────────────────────────────────────────────

def _path() -> str:
    path = os.environ.get("LUNARLENS_AUTH_FILE")
    if not path:
        sys.exit("Set LUNARLENS_AUTH_FILE to the accounts file (e.g. ~/.lunarlens/auth.json).")
    return os.path.expanduser(path)


def _read(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"secret": secrets.token_hex(32), "guest_epoch": 1, "users": {}}


def _write(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main(argv: list[str]) -> None:
    import argparse
    import getpass

    ap = argparse.ArgumentParser(prog="python -m server.auth", description="Manage LunarLens workspace sign-in.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add-user").add_argument("name")
    sub.add_parser("remove-user").add_argument("name")
    sub.add_parser("list")
    g = sub.add_parser("guest")
    g.add_argument("--hours", type=float, default=48)
    g.add_argument("--label", default="guest")
    g.add_argument("--base", default="https://lunarlens.online")
    sub.add_parser("revoke-guests")
    args = ap.parse_args(argv)

    path = _path()
    data = _read(path)
    if args.cmd == "add-user":
        name = args.name.strip().lower()
        if not name.isidentifier() or len(name) > 32:
            sys.exit("Use a short name: letters, digits and underscores.")
        pw = getpass.getpass(f"Password for {name} (at least {MIN_PASSWORD} characters): ")
        if len(pw) < MIN_PASSWORD:
            sys.exit("Too short.")
        if getpass.getpass("Again: ") != pw:
            sys.exit("The passwords differ.")
        data["users"][name] = hash_password(pw)
        _write(path, data)
        print(f"Saved {name}.")
    elif args.cmd == "remove-user":
        data["users"].pop(args.name.strip().lower(), None)
        _write(path, data)
        print("Removed; their sessions end on their next request.")
    elif args.cmd == "list":
        _write(path, data)
        print("\n".join(sorted(data["users"])) or "(no accounts)")
    elif args.cmd == "guest":
        _write(path, data)
        token, exp = Auth(data=data).guest_token(args.hours, args.label)
        print(f"{args.base.rstrip('/')}/guest/{token}")
        print("Valid until", time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(exp)))
    elif args.cmd == "revoke-guests":
        data["guest_epoch"] = int(data.get("guest_epoch", 1)) + 1
        _write(path, data)
        print("Every guest link and guest session issued so far is revoked.")


if __name__ == "__main__":
    main(sys.argv[1:])

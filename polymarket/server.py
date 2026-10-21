"""One process, one port: static frontend + live WebSocket.

No web framework. `websockets` handles the socket, and its `process_request`
hook answers plain HTTP requests off the same listener, so the dashboard and
the live feed share a single port with nothing but the standard library and
`websockets` in between.

    GET /                 -> static/index.html (home)
    GET /board, /leaderboard, /simulation -> static pages
    GET /active           -> redirect to /board
    GET /strategy         -> redirect to / (strategies live on home)
    GET /api/backtest     -> historical or synthetic window + per-tick signals
    GET /js/..., /css/... -> static files
    GET /healthz          -> plaintext ok
    WS  /ws               -> live JSON snapshots, and copy-trading commands back

Security: the WebSocket refuses cross-site browser origins, and copy-trading
commands are ignored unless the connection first presents COPY_CONTROL_TOKEN.
Connections without the token only see whether copying exists and is on --
never the wallet address, order log, strategy or stake.

Run it with `uv run polymarket/server.py` or `docker compose up --watch`.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import mimetypes
import os
import signal
import sys
from http import HTTPStatus
from pathlib import Path
from typing import Optional, Union
from urllib.parse import urlsplit

# Allow `python polymarket/server.py` as well as `python -m polymarket.server`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from websockets.asyncio.server import ServerConnection, serve  # noqa: E402
from websockets.datastructures import Headers  # noqa: E402
from websockets.http11 import Response  # noqa: E402

from polymarket.engine.backtest import build_backtest_payload  # noqa: E402
from polymarket.engine.copy_trading import control_token, copy_trader  # noqa: E402
from polymarket.engine.runner import runner  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
WS_PATH = "/ws"
BACKTEST_PATH = "/api/backtest"
MAX_AUTH_FAILURES = 5  # per connection, then it is closed

log = logging.getLogger("server")


# ---------------------------------------------------------------------------
# Static files
# ---------------------------------------------------------------------------


def _resolve_static(path: str) -> Optional[Path]:
    """Maps a URL path to a file inside static/, or None if it escapes."""
    clean = path.split("?", 1)[0].split("#", 1)[0]
    if clean in ("", "/"):
        clean = "/index.html"
    candidate = (STATIC_DIR / clean.lstrip("/")).resolve()
    try:
        candidate.relative_to(STATIC_DIR.resolve())
    except ValueError:
        return None  # directory traversal attempt
    if candidate.is_dir():
        candidate = candidate / "index.html"
    return candidate if candidate.is_file() else None


def _response(
    status: HTTPStatus,
    body: bytes,
    content_type: str,
    extra_headers: Optional[list[tuple[str, str]]] = None,
) -> Response:
    headers_list: list[tuple[str, str]] = [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-cache"),
    ]
    if extra_headers:
        headers_list.extend(extra_headers)
    headers = Headers(headers_list)
    return Response(status.value, status.phrase, headers, body)


def _allowed_extra_origins() -> set[str]:
    raw = os.environ.get("ALLOWED_ORIGINS") or ""
    return {o.strip().rstrip("/").lower() for o in raw.split(",") if o.strip()}


def origin_allowed(origin: Optional[str], host: Optional[str]) -> bool:
    """Blocks cross-site WebSocket hijacking.

    Browsers always send Origin on a WebSocket handshake, so a page on another
    site connecting to this server is refused. Non-browser clients send no
    Origin; they are let through but still need the control token for
    anything other than reading public data.
    """
    if origin is None:
        return True
    origin = origin.strip().rstrip("/").lower()
    if origin in _allowed_extra_origins():
        return True
    if not host:
        return False
    try:
        origin_host = urlsplit(origin).netloc
    except ValueError:
        return False
    return origin_host == host.strip().lower()


async def process_request(
    connection: ServerConnection, request
) -> Union[Response, None]:
    """Answers plain HTTP; returning None lets the WebSocket upgrade proceed."""
    path = request.path.split("?", 1)[0]

    if path == WS_PATH:
        if not origin_allowed(request.headers.get("Origin"), request.headers.get("Host")):
            log.warning("refused WebSocket from origin %r", request.headers.get("Origin"))
            return _response(HTTPStatus.FORBIDDEN, b"Forbidden origin", "text/plain; charset=utf-8")
        return None

    if path == "/healthz":
        return _response(HTTPStatus.OK, b"ok", "text/plain; charset=utf-8")

    if path == "/active":
        return _response(
            HTTPStatus.FOUND,
            b"",
            "text/plain; charset=utf-8",
            extra_headers=[("Location", "/board")],
        )

    if path == "/strategy" or path == "/strategy/":
        return _response(
            HTTPStatus.FOUND,
            b"",
            "text/plain; charset=utf-8",
            extra_headers=[("Location", "/")],
        )

    if path == BACKTEST_PATH:
        try:
            payload = await build_backtest_payload()
            body = json.dumps(payload).encode("utf-8")
            return _response(HTTPStatus.OK, body, "application/json; charset=utf-8")
        except Exception as err:  # noqa: BLE001
            log.exception("backtest failed: %s", err)
            body = json.dumps({"error": "backtest failed"}).encode("utf-8")
            return _response(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                body,
                "application/json; charset=utf-8",
            )

    target = _resolve_static(path)
    if target is None:
        return _response(HTTPStatus.NOT_FOUND, b"Not found", "text/plain; charset=utf-8")

    content_type, _ = mimetypes.guess_type(str(target))
    if content_type is None:
        content_type = "application/octet-stream"
    if content_type.startswith("text/") or content_type == "application/javascript":
        content_type = f"{content_type}; charset=utf-8"
    return _response(HTTPStatus.OK, target.read_bytes(), content_type)


# ---------------------------------------------------------------------------
# WebSocket fan-out
# ---------------------------------------------------------------------------

_clients: set[ServerConnection] = set()
_authorized: set[ServerConnection] = set()  # presented COPY_CONTROL_TOKEN
_auth_failures: dict[ServerConnection, int] = {}


def _with_private_copy(payload: dict) -> dict:
    """The same payload with the full copy status, for authorized clients."""
    return {**payload, "copy": copy_trader.get_status()}


async def _broadcast(payload: dict) -> None:
    if not _clients:
        return
    public_message = json.dumps(payload)
    private_message = json.dumps(_with_private_copy(payload)) if _authorized else None
    for client in list(_clients):
        message = private_message if client in _authorized else public_message
        try:
            await client.send(message)
        except Exception:  # noqa: BLE001 -- a dropped client is not an error
            _forget(client)


def _forget(connection: ServerConnection) -> None:
    _clients.discard(connection)
    _authorized.discard(connection)
    _auth_failures.pop(connection, None)


def token_matches(candidate: object) -> bool:
    """Constant-time check against COPY_CONTROL_TOKEN; never true when unset."""
    expected = control_token()
    if not expected or not isinstance(candidate, str):
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


async def _handle_auth(connection: ServerConnection, token: object) -> None:
    if token_matches(token):
        _authorized.add(connection)
        _auth_failures.pop(connection, None)
        log.info("copy-trading control unlocked for a connection")
        await connection.send(
            json.dumps({"type": "auth", "ok": True, "copy": copy_trader.get_status()})
        )
        return

    failures = _auth_failures.get(connection, 0) + 1
    _auth_failures[connection] = failures
    log.warning("rejected copy-trading token (%d/%d)", failures, MAX_AUTH_FAILURES)
    await connection.send(json.dumps({"type": "auth", "ok": False}))
    if failures >= MAX_AUTH_FAILURES:
        await connection.close(code=1008, reason="too many failed attempts")


async def _handle_client_message(connection: ServerConnection, raw: str) -> None:
    """The browser's only upstream channel: unlocking and copy-trading config.

    Credentials themselves never travel this way -- they are read server-side
    from .env and nothing here can set them. A connection must first send
    {"type": "auth", "token": ...} with COPY_CONTROL_TOKEN; copy_config from
    any other connection is ignored.
    """
    try:
        message = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return
    if not isinstance(message, dict):
        return

    if message.get("type") == "auth":
        await _handle_auth(connection, message.get("token"))
        return

    if message.get("type") != "copy_config":
        return
    if connection not in _authorized:
        await connection.send(json.dumps({"type": "auth", "ok": False, "required": True}))
        return

    enabled = message.get("enabled")
    strategy_id = message.get("strategyId")
    stake_usd = message.get("stakeUsd")

    status = copy_trader.set_config(
        enabled=enabled if isinstance(enabled, bool) else None,
        strategy_id=strategy_id if isinstance(strategy_id, str) else None,
        stake_usd=(
            float(stake_usd)
            if isinstance(stake_usd, (int, float)) and not isinstance(stake_usd, bool)
            else None
        ),
    )
    await connection.send(json.dumps({"type": "copy", "copy": status}))


async def ws_handler(connection: ServerConnection) -> None:
    _clients.add(connection)
    log.info("browser connected (%d live)", len(_clients))
    try:
        # First message carries the full window history so the chart can draw
        # the whole window immediately; later messages are deltas.
        initial = runner.build_payload(include_history=True)
        if initial is not None:
            await connection.send(json.dumps(initial))
        else:
            await connection.send(json.dumps({"type": "waiting"}))

        async for raw in connection:
            await _handle_client_message(connection, raw)
    except Exception:  # noqa: BLE001 -- normal disconnects land here too
        pass
    finally:
        _forget(connection)
        log.info("browser disconnected (%d live)", len(_clients))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def run() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))

    runner.on_broadcast(_broadcast)

    async with serve(
        ws_handler,
        host,
        port,
        process_request=process_request,
        ping_interval=20,
    ):
        log.info("board on http://localhost:%d", port)
        await runner.start()

        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:
                pass  # Windows
        await stop.wait()

        log.info("shutting down")
        await runner.stop()


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

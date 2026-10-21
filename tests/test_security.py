"""Security rails around real-money copy trading, no network.

Covers the WebSocket origin check, the control-token gate on copy_config,
redaction of the public copy status, and the rule that strategies marked
copyable = False (RL policies) can never be mirrored.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import InvalidStatus

from polymarket import server
from polymarket.engine import copy_trading
from polymarket.engine.copy_trading import copy_trader
from polymarket.engine.paper_trading import PaperTrade
from polymarket.strategies import STRATEGIES

TOKEN = "test-control-token-1234567890"


class FakeConnection:
    """Stands in for a websockets ServerConnection."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.closed = False

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True


@pytest.fixture
def token(monkeypatch):
    monkeypatch.setenv("COPY_CONTROL_TOKEN", TOKEN)
    return TOKEN


@pytest.fixture(autouse=True)
def restore_copy_trader():
    saved = (copy_trader._strategy_id, copy_trader._stake_usd, copy_trader._enabled)
    yield
    copy_trader._strategy_id, copy_trader._stake_usd, copy_trader._enabled = saved
    server._authorized.clear()
    server._auth_failures.clear()
    server._clients.clear()


def _send(connection: FakeConnection, message: dict) -> None:
    asyncio.run(server._handle_client_message(connection, json.dumps(message)))


# -- origin check -------------------------------------------------------------


@pytest.mark.parametrize(
    "origin, host, allowed",
    [
        (None, "localhost:8000", True),  # non-browser client
        ("http://localhost:8000", "localhost:8000", True),  # same origin
        ("https://board.onrender.com", "board.onrender.com", True),
        ("https://evil.example", "localhost:8000", False),  # cross-site page
        ("http://localhost:9999", "localhost:8000", False),  # other local port
        ("null", "localhost:8000", False),  # sandboxed iframe / file://
        ("https://evil.example", None, False),
    ],
)
def test_origin_allowed(origin, host, allowed, monkeypatch):
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    assert server.origin_allowed(origin, host) is allowed


def test_extra_allowed_origins(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://board.example.com, https://x.dev/")
    assert server.origin_allowed("https://board.example.com", "localhost:8000")
    assert server.origin_allowed("https://x.dev", "localhost:8000")
    assert not server.origin_allowed("https://evil.example", "localhost:8000")


def test_handshake_rejects_cross_site_origin():
    async def scenario():
        async with serve(
            server.ws_handler, "127.0.0.1", 0, process_request=server.process_request
        ) as srv:
            port = srv.sockets[0].getsockname()[1]
            url = f"ws://127.0.0.1:{port}/ws"

            with pytest.raises(InvalidStatus) as excinfo:
                async with connect(url, origin="https://evil.example"):
                    pass
            assert excinfo.value.response.status_code == 403

            async with connect(url, origin=f"http://127.0.0.1:{port}") as ws:
                first = json.loads(await ws.recv())
                assert first["type"] in ("waiting", "tick")

    asyncio.run(scenario())


# -- control token ------------------------------------------------------------


def test_token_never_matches_when_unset(monkeypatch):
    monkeypatch.delenv("COPY_CONTROL_TOKEN", raising=False)
    assert not server.token_matches("")
    assert not server.token_matches("anything")


def test_token_matches_only_exact_string(token):
    assert server.token_matches(token)
    assert not server.token_matches(token + "x")
    assert not server.token_matches(None)
    assert not server.token_matches(123)


def test_copy_config_ignored_without_auth(token):
    connection = FakeConnection()
    before = copy_trader._stake_usd
    _send(connection, {"type": "copy_config", "stakeUsd": 500})
    assert copy_trader._stake_usd == before
    assert connection.sent == [{"type": "auth", "ok": False, "required": True}]


def test_copy_config_ignored_when_control_disabled(monkeypatch):
    monkeypatch.delenv("COPY_CONTROL_TOKEN", raising=False)
    connection = FakeConnection()
    before = copy_trader._stake_usd
    _send(connection, {"type": "auth", "token": ""})
    _send(connection, {"type": "copy_config", "stakeUsd": before + 7})
    assert connection not in server._authorized
    assert copy_trader._stake_usd == before


def test_auth_then_copy_config_applies(token):
    connection = FakeConnection()
    _send(connection, {"type": "auth", "token": token})
    assert connection.sent[-1]["ok"] is True
    assert connection.sent[-1]["copy"]["authorized"] is True

    _send(connection, {"type": "copy_config", "stakeUsd": 42})
    assert copy_trader._stake_usd == 42
    assert connection.sent[-1]["type"] == "copy"


def test_stake_rejects_booleans(token):
    connection = FakeConnection()
    _send(connection, {"type": "auth", "token": token})
    before = copy_trader._stake_usd
    _send(connection, {"type": "copy_config", "stakeUsd": True})
    assert copy_trader._stake_usd == before


def test_repeated_bad_tokens_close_connection(token):
    connection = FakeConnection()
    for _ in range(server.MAX_AUTH_FAILURES):
        _send(connection, {"type": "auth", "token": "wrong"})
    assert connection.closed
    assert connection not in server._authorized


# -- redaction ----------------------------------------------------------------


def test_public_status_hides_account_details():
    public = copy_trader.get_public_status()
    assert set(public) == {"available", "enabled", "controlEnabled", "authorized"}
    assert public["authorized"] is False


def test_broadcast_sends_private_status_only_to_authorized(token):
    public_client = FakeConnection()
    private_client = FakeConnection()
    server._clients.update({public_client, private_client})
    server._authorized.add(private_client)

    asyncio.run(server._broadcast({"type": "tick", "copy": copy_trader.get_public_status()}))

    assert "orders" not in public_client.sent[-1]["copy"]
    assert "address" not in public_client.sent[-1]["copy"]
    assert "orders" in private_client.sent[-1]["copy"]
    assert private_client.sent[-1]["copy"]["authorized"] is True


# -- RL policies are never copyable ---------------------------------------------


@pytest.fixture
def rl_strategy(monkeypatch):
    """Temporarily registers a non-copyable strategy, as an RL policy would be."""
    from polymarket.strategies.base import Strategy

    class FakePolicy(Strategy):
        id = "rl-test-policy"
        name = "RL test policy"
        description = "learned"
        copyable = False

    policy = FakePolicy()
    monkeypatch.setitem(copy_trading.STRATEGIES_BY_ID, policy.id, policy)
    monkeypatch.setattr(copy_trading, "STRATEGIES", [*STRATEGIES, policy])
    return policy


def test_set_config_refuses_non_copyable_strategy(rl_strategy):
    before = copy_trader._strategy_id
    status = copy_trader.set_config(strategy_id=rl_strategy.id)
    assert copy_trader._strategy_id == before
    assert rl_strategy.id not in [s["id"] for s in status["strategies"]]


def test_mirror_never_schedules_non_copyable(rl_strategy):
    scheduled = []

    class Loop:
        def create_task(self, coro):
            scheduled.append(coro)
            coro.close()

    copy_trader._loop = Loop()
    copy_trader._enabled = True
    copy_trader._strategy_id = rl_strategy.id  # even if forced directly
    try:
        copy_trader._schedule_mirror(
            PaperTrade(
                id="1",
                strategy_id=rl_strategy.id,
                strategy_name=rl_strategy.name,
                timestamp=0,
                action="BUY",
                side="UP",
                price=0.5,
                shares=10,
                amount_usd=5,
                note="",
                condition_id="0x",
            )
        )
    finally:
        copy_trader._loop = None
    assert scheduled == []

"""The connection check uses loopback sockets only. No Kit or GPU required."""
import asyncio

import pytest
from aiohttp import WSCloseCode, WSMsgType, WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer

from mybench.__main__ import parser
from mybench.connection import create_app, serve


def test_connect_cli():
    assert parser().parse_args(["connect"]).port == 8765
    assert parser().parse_args(["connect", "--port", "9900"]).port == 9900
    with pytest.raises(ValueError):
        serve(0)


async def _roundtrip():
    async with TestClient(TestServer(create_app())) as client:
        page = await client.get("/")
        assert page.status == 200 and "发送测试信号" in await page.text()
        assert page.headers["Cache-Control"] == "no-store"
        info = await (await client.get("/health")).json()
        assert info["service"] == "mybench-link" and info["server"]
        assert (await client.get("/README.md")).status == 404
        assert (await client.get("/health", headers={"Host": "example.invalid"})).status == 403
        origin = str(client.make_url("/")).rstrip("/")
        for denied in (None, "http://example.invalid", origin + "1"):
            with pytest.raises(WSServerHandshakeError) as err:
                await client.ws_connect("/ws", origin=denied)
            assert err.value.status == 403
        # A Mac may forward to a different local port.
        for host in (origin.split("://")[1], "localhost:9876"):
            async with client.ws_connect("/ws", origin=f"http://{host}", headers={"Host": host}) as ws:
                await ws.send_json({"type": "ping", "seq": 1})
                assert await ws.receive_json(timeout=3) == {
                    "type": "pong", "seq": 1, "instance": info["instance"]}
                await ws.send_json({"type": "test", "seq": 2})
                message = await ws.receive_json(timeout=3)
                assert message["type"] == "receipt" and message["seq"] == 2
                assert message["instance"] == info["instance"] and len(message["receipt"]) == 8
                int(message["receipt"], 16)
        for data in ('{"type":"move","seq":1}', '{"type":"test","seq":true}', 'null', '{'):
            async with client.ws_connect("/ws", origin=origin) as ws:
                await ws.send_str(data)
                response = await ws.receive(timeout=3)
                assert response.type == WSMsgType.CLOSE and response.data == WSCloseCode.POLICY_VIOLATION


def test_connection_roundtrip():
    asyncio.run(_roundtrip())

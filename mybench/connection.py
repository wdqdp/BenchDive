"""Loopback-only HTTP/WebSocket check for the Mac control panel. No simulator imports."""
import json
from pathlib import Path
import re
import secrets
import socket

from aiohttp import WSMsgType, web

PAGE = Path(__file__).with_name("connection.html")
LOCAL = re.compile(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?")


def local_app(page_path, *, briefing=None):
    page = page_path.read_text(encoding="utf-8")

    @web.middleware
    async def local_only(request, handler):
        host = request.headers.get("Host", "")
        if not LOCAL.fullmatch(host):
            raise web.HTTPForbidden()
        origin = request.headers.get("Origin")
        if origin is not None and origin != f"http://{host}":
            raise web.HTTPForbidden()
        return await handler(request)

    async def index(request):
        intro = briefing is not None and not briefing.started
        return web.Response(text=briefing.html if intro else page, content_type="text/html", headers={
            "Cache-Control": "no-store",
            "X-BenchDive-Page": "briefing" if intro else "control",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": (
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "img-src data:; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; "
                "frame-ancestors 'none'; base-uri 'none'; "
                + ("form-action 'self'; media-src 'self'" if intro else "form-action 'none'")
            ),
        })

    app = web.Application(middlewares=[local_only])
    app.router.add_get("/", index)
    if briefing is not None:
        briefing.attach(app)
    return app


def create_app():
    instance = secrets.token_hex(4)
    server = socket.gethostname()
    app = local_app(PAGE)

    async def health(request):
        return web.json_response({"service": "mybench-link", "server": server, "instance": instance},
                                 headers={"Cache-Control": "no-store"})

    async def websocket(request):
        if not request.headers.get("Origin"):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=512, compress=False)
        await ws.prepare(request)
        async for msg in ws:
            try:
                data = json.loads(msg.data) if msg.type == WSMsgType.TEXT else None
            except ValueError:
                data = None
            if (not isinstance(data, dict) or set(data) != {"type", "seq"}
                    or data["type"] not in ("ping", "test") or type(data["seq"]) is not int
                    or not 0 < data["seq"] < 2**53):
                await ws.close(code=1008, message=b"expected ping or test")
                break
            reply = {"type": "pong", "seq": data["seq"], "instance": instance}
            if data["type"] == "test":
                reply.update(type="receipt", receipt=secrets.token_hex(4).upper())
                print(f"Test received  instance={instance}  receipt={reply['receipt']}", flush=True)
            await ws.send_json(reply)
        return ws

    app.router.add_get("/health", health)
    app.router.add_get("/ws", websocket)
    return app


def serve(port):
    if not 1 <= port <= 65535:
        raise ValueError("Port must be in 1..65535")
    web.run_app(create_app(), host="127.0.0.1", port=port, access_log=None)

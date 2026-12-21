"""Loopback browser control for a manual scene or the shared task selector."""
import asyncio
import json
import logging
import multiprocessing
from pathlib import Path
import secrets

from aiohttp import WSMsgType, web

from .connection import local_app
from .control import NewRound, STEPS, simulation_worker

MAX_RESET_RESTARTS = 2
RESET_TIMEOUT = 180
START_TIMEOUT = 300
PRELOAD_TIMEOUT = 300


def create_control_app(prompt, images, execute, *, briefing=None, new_round=None, release=None):
    clients = set()
    pending = None
    active_study = None
    idle = None
    # A new selection must not use the pipe until a cancelled recv has unwound.
    worker_lock = asyncio.Lock()

    def initial(views, study=None):
        data = dict(type="state", round=secrets.token_hex(16), frame=0, seq=1, count=0,
                    prompt=prompt, status="ready", images=views, last=None)
        if study:
            data.update(study.instructions(), status="loading")
        return data

    state = initial(images)

    def prepare(study):
        nonlocal state, pending, active_study
        if idle:
            idle.cancel()
        active_study = study
        state = initial(None, study)
        pending = asyncio.create_task(load_trial(study))

    def begin():
        if idle:
            idle.cancel()
        if state["status"] == "expired":
            prepare(active_study)

    def discard():
        nonlocal state, active_study
        # next_images reaps a worker blocked in initialization. If ready,
        # keep it warm for a new choice until the existing idle timer fires.
        if state["status"] in ("loading", "recovering"):
            pending.cancel()
        active_study = None
        state = initial(None)

    async def release_worker():
        async with worker_lock:
            try:
                await asyncio.to_thread(release)
            except Exception:
                logging.exception("Could not release the idle simulation")

    def expire():
        nonlocal pending
        if not briefing.started:
            state.update(status="expired", images=None)
            pending = asyncio.create_task(release_worker())

    if briefing:
        briefing.prepare = prepare
        briefing.begin = begin
        briefing.discard = discard
        briefing.preload_status = lambda: state["status"]
    app = local_app(Path(__file__).with_name("control.html"), briefing=briefing)

    async def send(ws, data):
        try:
            await asyncio.wait_for(ws.send_json(data), timeout=5)
        except (ConnectionError, RuntimeError, asyncio.TimeoutError):
            clients.discard(ws)
            await ws.close()

    async def broadcast(data):
        if briefing and not briefing.started:
            return
        await asyncio.gather(*(send(ws, data) for ws in tuple(clients)))

    async def load_trial(study):
        nonlocal idle
        # A failure before the first frame can safely retry the same draw.
        # Never replay a movement or submission after a worker failure.
        for attempt in range(MAX_RESET_RESTARTS + 1):
            if active_study is not study:
                return
            if attempt:
                state.update(status="recovering", recovery=dict(attempt=attempt, limit=MAX_RESET_RESTARTS))
                await broadcast(state.copy())
            try:
                async with worker_lock:
                    if active_study is not study:
                        return
                    views = await new_round(study)
            except (EOFError, OSError, RuntimeError):
                logging.exception("Could not load the selected scene (attempt %d)", attempt + 1)
            except Exception:
                logging.exception("Unexpected error while loading the selected scene")
                break
            else:
                if active_study is not study:
                    return
                state.pop("recovery", None)
                state.update(status="ready", images=views)
                if not briefing.started and release:
                    idle = asyncio.get_running_loop().call_later(PRELOAD_TIMEOUT, expire)
                await broadcast(state.copy())
                return
        if active_study is study:
            state.update(status="failed")
            await broadcast(state.copy())

    async def home():
        # Invalidate every connected tab before allowing the next selection.
        briefing.reset()
        await asyncio.gather(*(ws.close(code=4001, message=b"briefing") for ws in tuple(clients)))

    async def perform(action, amount, *, go_home=False):
        # Independent of the lifetime of the initiating socket.
        nonlocal active_study
        await broadcast({"type": "busy"})
        start = state["frame"]
        try:
            async for index, frames, views in execute(action, amount):
                if index == frames:  # Includes a rejected move (0, 0, None).
                    break
                state.update(frame=start + index, images=views,
                             progress=dict(action=action, amount=amount, index=index, total=frames))
                await broadcast(state.copy())
            else:
                raise RuntimeError("Simulation stopped before sending an action receipt")
        except Exception:
            logging.exception("Simulation stopped during action")
            state.update(status="failed")
        else:
            state.update(last=dict(action=action, amount=amount, frames=frames), status="ready")
            if frames:
                state.update(images=views, frame=start + frames,
                             count=state["count"] + 1,
                             status="finished" if action == "finish" else "ready")
            print(f"[BenchDive] action={action} amount={amount} frames={frames} "
                  f"frame={state['frame']} count={state['count']}", flush=True)
        state.pop("progress", None)
        if active_study and state["status"] == "finished":
            # The worker commits the report before sending the finish receipt.
            if go_home:
                await home()
                return
            following = active_study.next_trial()
            if following:
                active_study = following
                # Keep sockets attached to this session, but invalidate commands
                # from the previous trial, including those queued in other tabs.
                state.clear()
                state.update(initial(None, following))
                await broadcast(state.copy())
                await load_trial(following)
                return
        await broadcast(state.copy())

    async def begin_round():
        nonlocal state
        await broadcast(state.copy())
        try:
            views = await new_round(None)
        except Exception:
            logging.exception("Could not initialize a new round")
            state.update(status="restart_failed")
        else:
            state = initial(views)
        await broadcast(state.copy())

    def valid(data):
        if not (isinstance(data, dict) and set(data) == {"round", "frame", "seq", "action", "amount"}
                and data["round"] == state["round"]
                and type(data["frame"]) is int and data["frame"] == state["frame"]
                and type(data["seq"]) is int and data["seq"] == state["seq"]
                and isinstance(data["action"], str) and type(data["amount"]) is int):
            return False
        action, amount = data["action"], data["amount"]
        if action == "home":
            return briefing is not None and amount == 0 and state["status"] in ("ready", "finished", "failed")
        if action == "new_round":
            return (briefing is None and new_round is not None and amount == 0
                    and state["status"] in ("finished", "restart_failed"))
        if briefing and action in ("wait", "tilt_left", "tilt_right"):
            return False
        return state["status"] == "ready" and amount in STEPS.get(action, ())

    async def websocket(request):
        nonlocal pending
        if not request.headers.get("Origin") or (briefing and not briefing.started):
            raise web.HTTPForbidden()
        active = state
        ws = web.WebSocketResponse(heartbeat=15, max_msg_size=512, compress=False)
        await ws.prepare(request)
        if briefing and (not briefing.started or active is not state):
            await ws.close(code=4001, message=b"briefing")
            return ws
        clients.add(ws)
        try:
            await send(ws, state.copy())
            async for msg in ws:
                try:
                    data = json.loads(msg.data) if msg.type == WSMsgType.TEXT else None
                except ValueError:
                    data = None
                if briefing and (not briefing.started or active is not state):
                    break
                if not valid(data):
                    await send(ws, dict(state, rejected=True))
                    continue
                # Reserve the sequence number before yielding to any other client.
                action = data["action"]
                if action == "home" and state["status"] != "ready":
                    state["status"] = "returning"
                    pending = asyncio.create_task(home())
                elif action == "new_round":
                    state.update(status="restarting", seq=state["seq"] + 1)
                    pending = asyncio.create_task(begin_round())
                else:
                    state.update(status="busy", seq=state["seq"] + 1)
                    go_home = action == "home"
                    pending = asyncio.create_task(perform("finish" if go_home else action,
                                                          data["amount"], go_home=go_home))
        finally:
            clients.discard(ws)
        return ws

    async def shutdown(app):
        if idle:
            idle.cancel()
        await asyncio.gather(*(ws.close(code=1001) for ws in tuple(clients)))
        if pending:
            if state["status"] in ("loading", "recovering", "restarting"):
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    app.router.add_get("/ws", websocket)
    app.on_shutdown.append(shutdown)
    return app


class SimulationProcess:
    """Keep the web service and its clients alive across Kit process failures."""
    def __init__(self, gpu, layout=None, *, target=simulation_worker):
        self.ctx = multiprocessing.get_context("spawn")
        self.gpu, self.layout = gpu, layout
        self.target = target
        self.worker = self.parent = None

    def start(self, study=None):
        if self.worker is not None:
            raise RuntimeError("Previous simulation process is still active")
        parent, child = self.ctx.Pipe()
        worker = self.ctx.Process(target=self.target, args=(child, self.gpu, self.layout, study))
        try:
            worker.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.worker, self.parent = worker, parent

    def close(self, *, force=False):
        if self.worker is None:
            return
        worker, parent = self.worker, self.parent
        if not force:
            parent.close()
            worker.join(timeout=15)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=5)
        parent.close()
        if worker.is_alive():
            raise RuntimeError("Could not stop simulation process")
        worker.close()
        self.worker = self.parent = None

    async def execute(self, action, amount):
        self.parent.send((action, amount))
        while True:
            index, total, views = await asyncio.to_thread(self.parent.recv)
            yield index, total, views
            if index == total:
                return

    async def _reap(self):
        # Back may arrive during recovery. Don't let a still-running close()
        # clear the next worker's pipe after the initialization lock is released.
        cleanup = asyncio.create_task(asyncio.to_thread(self.close, force=True))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise

    async def next_images(self, timeout=RESET_TIMEOUT):
        try:
            images = await asyncio.wait_for(asyncio.to_thread(self.parent.recv), timeout)
            if not isinstance(images, dict) or not images.get("head") or not images.get("wrist"):
                raise RuntimeError("Missing cameras in the next observation")
            return images
        except (EOFError, OSError, RuntimeError, asyncio.CancelledError):
            # Terminate a hung writer to unblock recv before replacing its pipe.
            await self._reap()
            raise

    async def new_round(self, study):
        if self.worker is not None and self.worker.is_alive():
            try:
                self.parent.send(NewRound(study))
            except (EOFError, OSError):
                # Worker may have expired while on the selection page.
                await self._reap()
            else:
                return await self.next_images()
        if self.worker is not None:
            await self._reap()
        self.start(study)
        return await self.next_images(START_TIMEOUT)


def serve_control(port, gpu, layout=None, *, briefing=None):
    simulation = SimulationProcess(gpu, layout)
    try:
        prompt, images = "", None
        if briefing is None:
            simulation.start()
            try:
                images = simulation.parent.recv()
            except EOFError as exc:
                raise RuntimeError("Simulation exited before the first observation") from exc
            prompt = layout.prompt[0]
        app = create_control_app(prompt, images, simulation.execute, briefing=briefing,
                                 new_round=simulation.new_round, release=simulation.close)
        web.run_app(app, host="127.0.0.1", port=port)
    finally:
        simulation.close()

"""MCP pre-submit deadline: a separate process cannot block the clock or move without a grant."""

import asyncio
import multiprocessing
import time

from roboeden_action_tools.timing import planning_check

SECONDS = 30.0
REASON = "Planning timed out before trajectory submission; no action was executed."


class PlanningTimeout(Exception):
    pass


class Permit:
    def __init__(self, end, peer):
        self.end, self.peer, self.submitted = end, peer, False

    def check(self):
        if not self.submitted and time.monotonic() >= self.end:
            raise PlanningTimeout(REASON)

    def submit(self):
        if self.submitted:
            return  # Execution, including the protected postlude, is untimed.
        self.check()
        self.peer.send(("submit", None))
        if self.peer.recv() != "grant":
            raise PlanningTimeout(REASON)
        self.submitted = True


def worker(peer, factory):
    import os
    import sys
    # A native library writing to stdout must not corrupt the parent's MCP transport.
    os.dup2(sys.stderr.fileno(), 1)
    from mcp.server.fastmcp import FastMCP
    from .server import registry
    from .timed_controller import instrument

    current = None
    server = registry(FastMCP, lambda: instrument(factory(), lambda: current))
    peer.send(("ready", None))
    try:
        while True:
            req = peer.recv()
            if req is None:
                return
            name, arguments, end = req
            current = Permit(end, peer)
            token = planning_check.set(current.check)
            try:
                result = asyncio.run(server.call_tool(name, arguments))
                peer.send(("result", result))
            except Exception as exc:
                peer.send(("error", str(exc)))
            finally:
                planning_check.reset(token)
    except (EOFError, BrokenPipeError):
        return
    finally:
        peer.close()


class DeadlineDispatcher:
    def __init__(self, factory, capture, *, seconds=SECONDS, target=worker, on_wait_timeout=None):
        self.factory, self.capture, self.seconds, self.target = factory, capture, seconds, target
        self.on_wait_timeout = on_wait_timeout
        self.peer = self.process = self.pending = None
        self.views = None
        self.lock = asyncio.Lock()

    def prepare(self):
        # The launcher holds the exclusive controller lock. While no submission
        # is granted these are the current images, not last episode's images.
        self.views = self.capture()
        if self.process is None:
            ctx = multiprocessing.get_context("spawn")
            self.peer, child = ctx.Pipe()
            self.process = ctx.Process(target=self.target, args=(child, self.factory))
            self.process.start()
            child.close()
            if not self.peer.poll(30) or self.peer.recv() != ("ready", None):
                self.process.terminate()
                self.process.join()
                self.peer.close()
                raise RuntimeError("Planning worker did not become ready; no calls were admitted")

    async def exchange(self, name, args, end, admitted):
        peer = self.peer
        peer.send((name, args, end))
        while True:
            event, value = await asyncio.to_thread(peer.recv)
            if event == "submit":
                if time.monotonic() < end and not admitted.cancelled():
                    admitted.set_result(True)
                    self.views = None  # Never use a pre-motion frame after admission.
                    peer.send("grant")
                else:
                    peer.send("expired")
            elif event in ("result", "error"):
                if admitted.done() and not admitted.cancelled():
                    self.views = await asyncio.to_thread(self.capture)
                if event == "error":
                    raise RuntimeError(value)
                return value
            else:
                raise RuntimeError("Unexpected skill worker response")

    @staticmethod
    def consume(task):
        if not task.cancelled():
            task.exception()  # Timed-out callers no longer await their diagnostic receipt.

    async def refresh_before_timeout(self, end):
        # Slow calls get a fresh read of the host last-step camera cache. A fast
        # call cancels this timer before any extra sensor read or PNG encoding.
        lead = min(2.0, self.seconds / 2)
        await asyncio.sleep(max(0, end - lead - time.monotonic()))
        return await asyncio.to_thread(self.capture)

    async def call(self, name, args):
        end = time.monotonic() + self.seconds
        # A single planner issues serial calls. Never queue overlapping motion.
        if self.lock.locked():
            raise RuntimeError("An MCP action is already active")
        async with self.lock:
            if self.pending is not None and not self.pending.done():
                # The previous request expired before submission. A non-interruptible
                # native computation may need to unwind before its terminal receipt.
                await asyncio.wait({self.pending}, timeout=max(0, end - time.monotonic()))
                if not self.pending.done():
                    if self.views is None:
                        raise RuntimeError("Previous submitted trajectory has no terminal camera observation")
                    if self.on_wait_timeout:
                        self.on_wait_timeout(name, args, self.views)
                    return list(self.views)
            if self.views is None or self.peer is None:
                raise RuntimeError("Current robot camera set is unavailable; reconnect the skill server")
            admitted = asyncio.get_running_loop().create_future()
            task = self.pending = asyncio.create_task(self.exchange(name, args, end, admitted))
            task.add_done_callback(self.consume)
            refresh = asyncio.create_task(self.refresh_before_timeout(end))
            refresh.add_done_callback(self.consume)
            try:
                await asyncio.wait({task, admitted}, timeout=max(0, end - time.monotonic()),
                                   return_when=asyncio.FIRST_COMPLETED)
                if admitted.done() and not admitted.cancelled():
                    refresh.cancel()
                    return await asyncio.shield(task)
                if time.monotonic() >= end:
                    if refresh.done() and not refresh.cancelled() and refresh.exception() is None:
                        self.views = refresh.result()
                    return list(self.views)
                return task.result()
            finally:
                if not refresh.done():
                    refresh.cancel()
                if not admitted.done():
                    admitted.cancel()

    def close(self):
        if self.peer is not None:
            try:
                self.peer.send(None)
            except (BrokenPipeError, OSError):
                pass
            self.peer.close()
        if self.process is not None:
            self.process.join()

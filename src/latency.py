"""Hard deadlines and hedged (backup) requests for slow network calls."""
from __future__ import annotations

import queue
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

_POOL = ThreadPoolExecutor(max_workers=64, thread_name_prefix="hedge")


class DeadlineExceeded(Exception):
    pass


def hedged(fn, deadline_s: float, hedge_s: float, copies: int = 2):
    """Run fn; start another copy every hedge_s (or at once if all running copies failed).

    Returns the first successful result. Raises DeadlineExceeded at deadline_s, or the last
    error if every copy failed. Losing requests are left to finish in the background.
    """
    if deadline_s <= 0:
        raise DeadlineExceeded()
    end = time.monotonic() + deadline_s
    next_at = time.monotonic() + hedge_s
    pending, started, err = {_POOL.submit(fn)}, 1, None
    while True:
        until = min(end, next_at) if started < copies else end
        done, pending = wait(pending, timeout=max(0, until - time.monotonic()),
                             return_when=FIRST_COMPLETED)
        for f in done:
            if f.exception() is None:
                return f.result()
            err = f.exception()
        now = time.monotonic()
        if now >= end:
            raise DeadlineExceeded()
        if started < copies and (now >= next_at or not pending):
            pending, started, next_at = set(pending) | {_POOL.submit(fn)}, started + 1, now + hedge_s
        elif started >= copies and not pending:
            raise err


def stream_hedged(starters, deadline_s: float, hedge_s: float, on_text=None):
    """Stream from starters[0]; bring in the next one if there is no first token after hedge_s,
    or if a stream errors or ends blank. Each starter returns an iterator of (text, finish_reason).

    on_text(text_so_far) is called in the caller's thread. Returns (text, finish_reason, index) of
    the first stream to finish with text. Raises DeadlineExceeded, or the last error if all failed.
    """
    q: queue.Queue = queue.Queue()

    def run(i):
        try:
            fin = None
            for text, f in starters[i]():
                fin = f or fin
                if text:
                    q.put((i, "text", text))
            q.put((i, "end", fin))
        except Exception as e:
            q.put((i, "error", e))

    end = time.monotonic() + deadline_s
    buf, owner, failed, err = {0: ""}, None, set(), None
    _POOL.submit(run, 0)
    next_at = time.monotonic() + hedge_s
    while True:
        now = time.monotonic()
        if now >= end:
            raise DeadlineExceeded()
        more = len(buf) < len(starters)
        if more and ((owner is None and now >= next_at) or len(failed) == len(buf)):
            i = len(buf)
            buf[i], next_at = "", now + hedge_s
            _POOL.submit(run, i)
            continue
        if not more and len(failed) == len(buf):
            raise err
        wait_s = end - now
        if more and owner is None:
            wait_s = min(wait_s, max(next_at - now, 0.001))
        try:
            i, kind, data = q.get(timeout=wait_s)
        except queue.Empty:
            continue
        if kind == "text":
            buf[i] += data
            if owner is None:
                owner = i
            if i == owner and on_text:
                on_text(buf[i])
        elif kind == "end" and buf[i].strip():
            return buf[i], data, i
        else:
            err = data if kind == "error" else ValueError("empty answer")
            failed.add(i)
            if owner == i:
                owner = next((j for j in buf if j not in failed and buf[j].strip()), None)

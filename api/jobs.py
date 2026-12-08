"""In-memory job queue so long backtests don't hold an HTTP request open.

One worker on purpose: the sentiment model and several caches in src/ are
module-level globals and were never written for concurrent use.
"""

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

MAX_FINISHED = 50


class JobQueue:
    def __init__(self, workers=1):
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="orthrus-job")
        self._jobs = {}
        self._lock = threading.Lock()

    def submit(self, kind, params, fn, *args, **kwargs):
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "kind": kind,
            "params": params,
            "status": "queued",
            "created": time.time(),
            "started": None,
            "finished": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._prune()
        self._executor.submit(self._run, job_id, fn, args, kwargs)
        return self.get(job_id)

    def get(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def _update(self, job_id, **fields):
        with self._lock:
            self._jobs[job_id].update(fields)

    def _run(self, job_id, fn, args, kwargs):
        self._update(job_id, status="running", started=time.time())
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:  # surfaced to the client, logged with traceback here
            logging.exception("Job %s failed", job_id)
            self._update(job_id, status="failed", error=_message(exc), finished=time.time())
        else:
            self._update(job_id, status="done", result=result, finished=time.time())

    def _prune(self):
        finished = [j for j in self._jobs.values() if j["finished"]]
        finished.sort(key=lambda j: j["finished"])
        for job in finished[:-MAX_FINISHED]:
            del self._jobs[job["id"]]


def _message(exc):
    from api.service import AnalysisError

    if isinstance(exc, AnalysisError):
        return str(exc)
    text = str(exc).strip()
    if "Missing Alpaca API keys" in text:
        return "Alpaca API keys are not set. Add them to .env and restart the server."
    return text or exc.__class__.__name__

# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""In-memory background jobs for indexing and query.

Jobs live in the MCP server process. Index files on disk are the durable
record; a restart drops in-flight job rows. That keeps a long index from
holding an MCP tool call open until the client times out.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str], None]
JobFn = Callable[..., dict[str, Any]]


def _now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()


@dataclass
class Job:
    """One index or query run."""

    id: str
    workspace: str
    kind: str
    status: str = "queued"
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    progress: str = "queued"
    error: str | None = None
    result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready snapshot."""
        return {
            "id": self.id,
            "workspace": self.workspace,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "progress": self.progress,
            "error": self.error,
            "result": self.result,
        }


class JobManager:
    """Run callables on daemon threads and record their status."""

    def __init__(self) -> None:
        """Create an empty job table."""
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def has_active(self, workspace: str, kind: str) -> Job | None:
        """Return a queued or running job of ``kind`` in ``workspace``, if any."""
        with self._lock:
            for job in self._jobs.values():
                if (
                    job.workspace == workspace
                    and job.kind == kind
                    and job.status in {"queued", "running"}
                ):
                    return job
        return None

    def start(self, *, workspace: str, kind: str, fn: JobFn) -> dict[str, Any]:
        """Start ``fn`` and return the queued job snapshot.

        Parameters
        ----------
        workspace : str
            Workspace name stored on the job.
        kind : str
            ``index`` or ``query``.
        fn : JobFn
            Called with a ``progress`` callback. Returns a JSON-ready dict.

        Returns
        -------
        dict[str, Any]
            The job snapshot at queue time.
        """
        job = Job(id=uuid.uuid4().hex, workspace=workspace, kind=kind)
        with self._lock:
            self._jobs[job.id] = job
            snapshot = job.to_dict()
        thread = threading.Thread(
            target=self._run,
            args=(job, fn),
            name=f"graphrag-{job.id[:8]}",
            daemon=True,
        )
        thread.start()
        return snapshot

    def get(self, job_id: str) -> dict[str, Any]:
        """Return one job, or raise ``KeyError`` when the id is unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                msg = f"Unknown job {job_id}"
                raise KeyError(msg)
            return job.to_dict()

    def list(self, workspace: str | None = None) -> list[dict[str, Any]]:
        """List jobs, newest first, optionally filtered by workspace."""
        with self._lock:
            jobs = list(self._jobs.values())
        if workspace is not None:
            jobs = [job for job in jobs if job.workspace == workspace]
        jobs.sort(key=lambda job: job.created_at, reverse=True)
        return [job.to_dict() for job in jobs]

    def _run(self, job: Job, fn: JobFn) -> None:
        """Execute ``fn`` and record success or failure."""
        with self._lock:
            job.status = "running"
            job.started_at = _now()
            job.progress = "running"

        def progress(message: str) -> None:
            with self._lock:
                job.progress = message

        try:
            result = fn(progress=progress)
        except Exception as exc:
            logger.exception("Job %s failed", job.id)
            with self._lock:
                job.status = "failed"
                job.finished_at = _now()
                job.progress = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
            return
        with self._lock:
            job.status = "succeeded"
            job.finished_at = _now()
            job.progress = "succeeded"
            job.result = result

# -*- coding: utf-8 -*-
"""
任务队列：提交后立刻返回 task_id，后台线程执行，调用方用长轮询取结果。

这样设计是为了迁就扣子的约束：插件节点默认 2 分钟超时，而 ComfyUI 出一张图可能要
几十秒到几分钟。插件只负责「提交」和「查询」，不等待整个任务。
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

QUEUED, RUNNING, DONE, ERROR = "queued", "running", "done", "error"


class JobStore:
    def __init__(self, max_workers: int = 1):
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="drama-job")

    def submit(self, kind: str, params: dict, fn: Callable[[dict], dict]) -> dict:
        job = {
            "task_id": uuid.uuid4().hex[:16],
            "kind": kind,
            "status": QUEUED,
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "params": params,
            "result": None,
            "error": None,
            "steps": [],
            "elapsed_sec": None,
        }
        with self._lock:
            self._jobs[job["task_id"]] = job
        self._pool.submit(self._run, job, fn)
        return self.public(job)

    def _run(self, job: dict, fn: Callable[[dict], dict]) -> None:
        job["status"] = RUNNING
        job["started_at"] = time.time()
        try:
            job["result"] = fn(job)
            job["status"] = DONE
        except Exception as exc:  # 把异常文本带回给调用方，方便在扣子里直接看到原因
            job["status"] = ERROR
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["traceback"] = traceback.format_exc()
        finally:
            job["finished_at"] = time.time()
            job["elapsed_sec"] = round(job["finished_at"] - job["started_at"], 1)

    def get(self, task_id: str) -> dict | None:
        with self._lock:
            return self._jobs.get(task_id)

    def latest(self, kind: str, where: Callable[[dict], bool] | None = None) -> dict | None:
        """最近提交的某一类任务（比如某一集的出片）。给「成片好了吗」这种不带 task_id 的查询用。"""
        with self._lock:
            jobs = [job for job in self._jobs.values() if job["kind"] == kind and (where is None or where(job))]
        return max(jobs, key=lambda job: job["created_at"]) if jobs else None

    def active(self, kind: str, where: Callable[[dict], bool] | None = None) -> list[dict]:
        """排队中或正在跑的某一类任务。"""
        with self._lock:
            return [job for job in self._jobs.values()
                    if job["status"] in (QUEUED, RUNNING) and job["kind"] == kind and (where is None or where(job))]

    def wait(self, task_id: str, seconds: float, poll: float = 1.0) -> dict | None:
        """长轮询：最多等 seconds 秒，直到任务结束或超时。"""
        deadline = time.time() + max(0.0, seconds)
        while True:
            job = self.get(task_id)
            if job is None or job["status"] in (DONE, ERROR):
                return job
            if time.time() >= deadline:
                return job
            time.sleep(poll)

    @staticmethod
    def note(job: dict, message: str) -> None:
        job["steps"].append(f"{time.strftime('%H:%M:%S')} {message}")

    @staticmethod
    def public(job: dict) -> dict:
        """对外返回的形态（不带 traceback）。"""
        out = {k: job[k] for k in ("task_id", "kind", "status", "created_at", "started_at",
                                   "finished_at", "elapsed_sec", "result", "error", "steps")}
        out["finished"] = job["status"] in (DONE, ERROR)
        return out

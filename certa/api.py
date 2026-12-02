"""Local FastAPI service with bounded background jobs and persistent artifacts."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
from threading import Event, Lock
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .benchmark import FAMILIES, generate, machine, run_suite, to_csv, to_markdown
from .model import parse_problem, read_problem_text
from .quality import Tolerances
from .solver import Config, VERIFIED, solve
from .verify import verify

logger = logging.getLogger(__name__)
MAX_BODY = 16 * 1024**2
DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


class Generate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: int = Field(24, ge=1, le=100000)
    variables: int = Field(40, ge=1, le=100000)
    density: float = Field(0.08, gt=0, le=1)
    seed: int = Field(17, ge=0, le=2**32 - 1)
    family: str = "sparse"
    spread: int = Field(6, ge=0, le=12)


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    problem_id: str
    config: dict[str, Any] = Field(default_factory=dict)
    tolerances: dict[str, float] = Field(default_factory=dict)
    warm_start_certificate: dict[str, Any] | None = None
    warm_start_problem_id: str | None = None


class Benchmark(Start):
    repeats: int = Field(2, ge=1, le=5)


class Verification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    problem_id: str
    certificate: dict
    exact: bool = False


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def json_text(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "metadata.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS problems (
                    id TEXT PRIMARY KEY, name TEXT, hash TEXT, source TEXT, created TEXT, metadata TEXT
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, problem_id TEXT, kind TEXT, status TEXT, created TEXT,
                    finished TEXT, runtime REAL, iterations INTEGER, settings TEXT, error TEXT
                );
            """)
            db.execute("""UPDATE jobs SET status='INTERRUPTED', finished=?
                          WHERE status IN ('QUEUED','RUNNING')""", (timestamp(),))

    def connect(self):
        db = sqlite3.connect(self.database, factory=ClosingConnection)
        db.row_factory = sqlite3.Row
        return db

    def artifact(self, kind, identity):
        return self.root / f"{kind}-{identity}.json"

    @staticmethod
    def write(path, value):
        stage = path.with_suffix(".tmp")
        stage.write_text(json_text(value), encoding="utf-8")
        stage.replace(path)

    def add_problem(self, problem, source, metadata=None):
        from .solver import problem_info
        if problem.A.nnz > 800000 or max(problem.A.shape) > 110000:
            raise ValueError("Problem exceeds dimension or nonzero limit")
        identity = uuid4().hex
        info = {"id": identity, **problem_info(problem), "source": source, "generator": metadata}
        self.write(self.artifact("problem", identity), problem.payload())
        with self.connect() as db:
            db.execute("INSERT INTO problems VALUES (?,?,?,?,?,?)",
                       (identity, problem.name, info["hash"], source, timestamp(), json_text(info)))
        return info

    def problem(self, identity, *, meta=False):
        with self.connect() as db:
            row = db.execute("SELECT metadata FROM problems WHERE id=?", (identity,)).fetchone()
        if row is None:
            raise HTTPException(404, "Problem not found")
        if meta:
            return json.loads(row["metadata"])
        return parse_problem(json.loads(self.artifact("problem", identity).read_text(encoding="utf-8")))

    def job(self, identity, *, kind=None):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (identity,)).fetchone()
        if row is None or (kind and kind != row["kind"]):
            raise HTTPException(404, "Run not found")
        info = dict(row)
        info["settings"] = json.loads(info["settings"])
        return info

    def jobs(self, limit=100):
        with self.connect() as db:
            return [dict(r) for r in db.execute("""SELECT id,problem_id,kind,status,created,finished,runtime,iterations
                                                   FROM jobs ORDER BY created DESC LIMIT ?""", (limit,))]

    def summary(self):
        with self.connect() as db:
            counts = db.execute("SELECT kind,status,COUNT(*) AS count FROM jobs GROUP BY kind,status").fetchall()
            mean = db.execute("SELECT AVG(runtime) FROM jobs WHERE kind='solver'").fetchone()[0]
        terminal = [r for r in counts if r["kind"] == "solver" and r["status"] not in {"QUEUED", "RUNNING"}]
        checked = sum(r["count"] for r in terminal if r["status"] in VERIFIED)
        total = sum(r["count"] for r in terminal)
        return {"experiments": sum(r["count"] for r in counts), "verified": checked,
                "verification_rate": checked / total if total else None, "average_runtime": mean}

    def problem_list(self):
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT metadata FROM problems ORDER BY created DESC LIMIT 50")]

    def report(self, job):
        path = self.artifact(job["kind"], job["id"])
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()


class Jobs:
    def __init__(self, store):
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="certa")
        self.lock = Lock()
        self.active = {}

    def submit(self, request, kind):
        problem = self.store.problem(request.problem_id)
        config = Config(**request.config)
        if config.max_iterations > 250000 or config.time_limit > 120 or config.memory_mb > 2048 or config.batch_size > 1024:
            raise ValueError("Run exceeds server iteration, time, batch, or memory limits")
        tolerance = Tolerances(**request.tolerances)
        warm_start = None
        if getattr(request, "warm_start_certificate", None) is not None:
            from .verify import verify
            previous = request.warm_start_certificate
            previous_problem = (self.store.problem(request.warm_start_problem_id)
                                if getattr(request, "warm_start_problem_id", None)
                                else problem)
            checked = verify(previous_problem, previous)
            if checked["status"] not in {"NUMERICALLY_VERIFIED_WITHIN_TOLERANCE", "OPTIMAL_CERTIFIED",
                                         "INFEASIBLE_CERTIFIED", "UNBOUNDED_CERTIFIED"}:
                raise ValueError("Warm-start certificate is not independently verified")
            if previous["kind"] != "solution":
                raise ValueError("Warm starts require a solution certificate")
            warm_start = (previous["x"], previous["y"])
        identity = uuid4().hex
        with self.lock:
            if len(self.active) >= 4:
                raise HTTPException(429, "Solver queue is full")
            task = {"cancel": Event(), "events": [], "latest": None}
            with self.store.connect() as db:
                db.execute("""INSERT INTO jobs (id,problem_id,kind,status,created,settings) VALUES (?,?,?,?,?,?)""",
                           (identity, request.problem_id, kind, "QUEUED", timestamp(), json_text(request.model_dump())))
            self.active[identity] = task
        self.pool.submit(self.run, identity, kind, problem, config, tolerance, warm_start, task,
                         getattr(request, "repeats", 1),
                         self.store.problem(request.problem_id, meta=True)["generator"] or {})
        return self.store.job(identity)

    def run(self, identity, kind, problem, config, tolerance, warm_start, task, repeats, metadata):
        def emit(event, item):
            with self.lock:
                if len(task["events"]) < 40000:
                    task["events"].append((event, dict(item)))
                if event in {"metric", "benchmark"}:
                    task["latest"] = item
        try:
            with self.store.connect() as db:
                db.execute("UPDATE jobs SET status='RUNNING' WHERE id=?", (identity,))
            if kind == "solver":
                output = solve(problem, config, tolerance, emit=emit, cancelled=task["cancel"].is_set,
                               warm_start=warm_start)
            else:
                output = run_suite([(problem, metadata)], repeats=repeats, config=config, tolerance=tolerance,
                                   emit=lambda item: emit("benchmark", item), cancelled=task["cancel"].is_set)
            self.store.write(self.store.artifact(kind, identity), output)
            with self.store.connect() as db:
                db.execute("UPDATE jobs SET status=?,finished=?,runtime=?,iterations=? WHERE id=?",
                           (output["status"], timestamp(), output.get("runtime"), output.get("iterations"), identity))
        except Exception:
            logger.exception("Job %s failed", identity)
            with self.store.connect() as db:
                db.execute("UPDATE jobs SET status='FAILED',finished=?,error=? WHERE id=?",
                           (timestamp(), "Worker failed. See the server log.", identity))
        finally:
            with self.lock:
                self.active.pop(identity, None)

    def snapshot(self, identity, cursor=0):
        with self.lock:
            task = self.active.get(identity)
            return (task["events"][cursor:], task["latest"], True) if task else ([], None, False)


def create_app(root=None):
    service = FastAPI(title="CERTA", version="0.1.0")
    storage = None
    jobs = None
    startup_lock = Lock()

    def resources():
        nonlocal storage, jobs
        with startup_lock:
            if storage is None:
                storage = Store(root or os.environ.get("CERTA_DATA_DIR", ".certa"))
                jobs = Jobs(storage)
        return storage, jobs

    @service.middleware("http")
    async def declared_size(request, call_next):
        header = request.headers.get("content-length")
        if header and (not header.isdigit() or int(header) > MAX_BODY):
            return JSONResponse({"detail": "Body exceeds 16 MiB or has an invalid length"}, status_code=413)
        return await call_next(request)

    async def bounded_body(request):
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_BODY:
                raise HTTPException(413, "Body exceeds 16 MiB")
            body.extend(chunk)
        return body

    async def validated(request, model):
        return model.model_validate_json(await bounded_body(request))

    for cls in (KeyError, TypeError, ValueError, UnicodeError):
        service.add_exception_handler(cls, lambda request, exc: JSONResponse({"detail": str(exc)}, status_code=422))

    @service.get("/api/system/info")
    def system_info():
        return machine()

    @service.get("/api/system/capabilities")
    def system_capabilities():
        return {**machine()["backends"], "inputs": ["MPS", "JSON"], "families": FAMILIES,
                "config": [f.name for f in fields(Config)], "local_workers": 1}

    @service.get("/api/problems")
    def problems():
        return resources()[0].problem_list()

    @service.post("/api/problems/upload")
    async def upload(request: Request, filename: str = "problem.json"):
        payload = (await bounded_body(request)).decode("utf-8-sig")
        return await asyncio.to_thread(lambda: resources()[0].add_problem(
            read_problem_text(payload, Path(filename).suffix), "upload"))

    @service.post("/api/problems/generate")
    def generated(params: Generate):
        problem, meta = generate(**params.model_dump())
        return resources()[0].add_problem(problem, "synthetic", meta)

    @service.get("/api/problems/{identity}")
    def problem_info(identity: str):
        return resources()[0].problem(identity, meta=True)

    @service.post("/api/solver/start", status_code=202)
    def start(params: Start):
        return resources()[1].submit(params, "solver")

    @service.get("/api/solver/{identity}/status")
    def status(identity: str):
        store, workers = resources()
        job = store.job(identity)
        return {**job, "latest": workers.snapshot(identity)[1]}

    @service.post("/api/solver/{identity}/cancel")
    def cancel(identity: str):
        store, workers = resources()
        job = store.job(identity)
        with workers.lock:
            task = workers.active.get(identity)
            if task is not None:
                task["cancel"].set()
        return {**job, "cancellation_requested": task is not None}

    @service.get("/api/solver/{identity}/events")
    async def events(identity: str, request: Request):
        store, workers = await asyncio.to_thread(resources)
        await asyncio.to_thread(store.job, identity)

        async def stream():
            cursor = 0
            idle = 0
            while not await request.is_disconnected():
                items, _, active = workers.snapshot(identity, cursor)
                for kind, item in items:
                    yield f"event: {kind}\ndata: {json_text(item)}\n\n"
                cursor += len(items)
                if not active:
                    job = await asyncio.to_thread(store.job, identity)
                    if not cursor:
                        report = await asyncio.to_thread(store.report, job)
                        if report:
                            groups = (("metric", "trace"), ("decision", "decisions"), ("graph", "graph")) if job["kind"] == "solver" else (("benchmark", "records"),)
                            for event, key in groups:
                                for item in report.get(key, ()):
                                    yield f"event: {event}\ndata: {json_text(item)}\n\n"
                    yield f"event: finished\ndata: {json_text(job)}\n\n"
                    break
                idle += 1
                if idle % 30 == 0:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(0.12)
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @service.get("/api/solver/{identity}/{field}")
    def solver_artifact(identity: str, field: str):
        if field not in {"metrics", "decisions", "graph", "solution", "certificate", "result"}:
            raise HTTPException(404, "Unknown artifact")
        store, workers = resources()
        job = store.job(identity, kind="solver")
        report = store.report(job)
        if report is None:
            event = {"metrics": "metric", "decisions": "decision", "graph": "graph"}.get(field)
            if event:
                return [item for name, item in workers.snapshot(identity)[0] if name == event]
            raise HTTPException(404, "Artifact is unavailable")
        if field == "result":
            return report
        key = "trace" if field == "metrics" else field
        if report.get(key) is None:
            raise HTTPException(404, "Artifact is unavailable")
        return report[key]

    @service.post("/api/certificates/verify")
    async def verify_certificate(request: Request):
        params = await validated(request, Verification)
        return await asyncio.to_thread(lambda: verify(resources()[0].problem(params.problem_id),
                                                      params.certificate, exact=params.exact))

    @service.post("/api/benchmarks/run", status_code=202)
    def start_bench(params: Benchmark):
        return resources()[1].submit(params, "benchmark")

    @service.get("/api/benchmarks/{identity}")
    def benchmark(identity: str):
        store, workers = resources()
        job = store.job(identity, kind="benchmark")
        return {**job, "report": store.report(job), "latest": workers.snapshot(identity)[1]}

    @service.get("/api/experiments")
    def experiments():
        return resources()[0].jobs()

    @service.get("/api/experiments/summary")
    def experiment_summary():
        return resources()[0].summary()

    @service.get("/api/experiments/{identity}")
    def experiment(identity: str):
        store = resources()[0]
        job = store.job(identity)
        return {**job, "report": store.report(job)}

    @service.get("/api/experiments/{identity}/export")
    def export(identity: str, format: str = "json"):
        store = resources()[0]
        job = store.job(identity)
        report = store.report(job)
        if report is None:
            raise HTTPException(404, "Experiment artifact is unavailable")
        if format == "json":
            return FileResponse(store.artifact(job["kind"], identity), filename=f"certa-{identity}.json")
        if job["kind"] != "benchmark" or format not in {"csv", "md"}:
            raise HTTPException(422, "Supported export formats are JSON, benchmark CSV, and benchmark Markdown")
        return StreamingResponse(iter([to_csv(report) if format == "csv" else to_markdown(report)]),
                                 media_type="text/csv" if format == "csv" else "text/markdown",
                                 headers={"Content-Disposition": f'attachment; filename="certa-{identity}.{format}"'})

    @service.delete("/api/experiments/{identity}")
    def delete(identity: str):
        store, workers = resources()
        job = store.job(identity)
        with workers.lock:
            if identity in workers.active:
                raise HTTPException(409, "Cancel the active job before deletion")
        with store.connect() as db:
            db.execute("DELETE FROM jobs WHERE id=?", (identity,))
        store.artifact(job["kind"], identity).unlink(missing_ok=True)
        return {"deleted": identity}

    if DIST.is_dir():
        service.mount("/", StaticFiles(directory=DIST, html=True), name="dashboard")

    return service


app = create_app()


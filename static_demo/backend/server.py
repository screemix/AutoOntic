"""Local HTTP server: static presentation + asynchronous person-search API."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.cookies import SimpleCookie, CookieError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlparse, unquote

from backend.pipeline import ROOT, PipelineSetupError, WikonticPipeline, configuration_errors, load_environment

log = logging.getLogger(__name__)
ACTIVE = {"queued", "searching", "initializing", "extracting", "connecting"}


def is_within(path, directory):
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


class Jobs:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.Lock()
        self.items = {}

    def submit(self, person, session):
        with self.lock:
            now = time.time()
            self.items = {k: v for k, v in self.items.items()
                          if v["status"] in ACTIVE or now - v["created"] < 3600}
            if any(v["session"] == session and v["status"] in ACTIVE for v in self.items.values()):
                raise ValueError("Поиск уже выполняется. Дождитесь результата.")
            if sum(v["status"] in ACTIVE for v in self.items.values()) >= 8:
                raise ValueError("Очередь поиска заполнена. Попробуйте позже.")
            job_id = secrets.token_hex(16)
            self.items[job_id] = {"id": job_id, "session": session, "created": now,
                                  "status": "queued", "message": "Запрос в очереди…"}
        self.pool.submit(self.run, job_id, person, session)
        return job_id

    def run(self, job_id, person, session):
        def progress(status, message):
            with self.lock:
                self.items[job_id].update(status=status, message=message)
        try:
            result = self.pipeline.run(person, session, job_id, progress)
            with self.lock:
                self.items[job_id].update(status="done", message="Граф построен.", result=result)
        except Exception as exc:
            # Do not send provider errors (which may contain credentials/URLs) to the browser.
            log.error("Person search %s failed (%s)", job_id, type(exc).__name__)
            errors = configuration_errors()
            message = " ".join(errors) if errors else (
                "Не удалось построить граф. Проверьте подключение к API поиска, модель Wikontic, "
                "MongoDB и индексы (инструкции в README), затем повторите запрос.")
            if isinstance(exc, PipelineSetupError):
                message = str(exc)
            progress("error", message)

    def get(self, job_id, session):
        with self.lock:
            item = self.items.get(job_id)
            if not item or item["session"] != session:
                return None
            return {k: v for k, v in item.items() if k not in {"session", "created"}}


class Handler(BaseHTTPRequestHandler):
    def json_response(self, status, body, cookie=None):
        payload = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if cookie:
            self.send_header("Set-Cookie", f"wikontic_session={cookie}; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000")
        self.end_headers()
        self.wfile.write(payload)

    def session(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
            value = cookie.get("wikontic_session")
            if value and len(value.value) == 64 and all(c in "0123456789abcdef" for c in value.value):
                return value.value, False
        except CookieError:
            pass
        return secrets.token_hex(32), True

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            errors = configuration_errors()
            return self.json_response(200, {"configured": not errors, "errors": errors})
        if path.startswith("/api/jobs/"):
            session, _ = self.session()
            item = self.server.jobs.get(path.rsplit("/", 1)[-1], session)
            return self.json_response(200 if item else 404, item or {"error": "Запрос не найден или истёк."})
        # Explicit allowlist: never serve .env, backend source, or sibling files.
        relative = unquote(path).lstrip("/") or "index.html"
        target = (ROOT / relative).resolve()
        prefix = relative.split("/", 1)[0]
        allowed = relative in {"index.html", "person.html", "walkthrough.html", "autoontic.html", "ontology.html"} or (
            prefix in {"css", "js", "assets"} and is_within(target, ROOT / prefix)
            and not any(part.startswith(".") for part in Path(relative).parts))
        if not allowed or not is_within(target, ROOT) or not target.is_file():
            return self.json_response(404, {"error": "Страница не найдена."})
        import mimetypes
        payload = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path != "/api/person-search":
            return self.json_response(404, {"error": "Неизвестный API."})
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            return self.json_response(403, {"error": "Недопустимый источник запроса."})
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self.json_response(415, {"error": "Ожидается JSON."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError()
            body = json.loads(self.rfile.read(size))
            person = body.get("person") if isinstance(body, dict) else None
            if not isinstance(person, str) or not 2 <= len(person.strip()) <= 200 or any(ord(c) < 32 for c in person):
                raise ValueError()
        except (ValueError, UnicodeDecodeError):
            return self.json_response(400, {"error": "Введите имя человека (от 2 до 200 символов)."})
        errors = configuration_errors()
        if errors:
            return self.json_response(503, {"error": " ".join(errors)})
        session, fresh = self.session()
        try:
            job_id = self.server.jobs.submit(person.strip(), session)
        except ValueError as exc:
            return self.json_response(429, {"error": str(exc)})
        return self.json_response(202, {"id": job_id}, session if fresh else None)


def create_server(host="127.0.0.1", port=8000, pipeline=None):
    server = ThreadingHTTPServer((host, port), Handler)
    server.jobs = Jobs(pipeline or WikonticPipeline(load_environment()))
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    server = create_server(args.host, args.port)
    print(f"Demo: http://{args.host}:{args.port}/ | Person search: /person.html", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.jobs.pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()

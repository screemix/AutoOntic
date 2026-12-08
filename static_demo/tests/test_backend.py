"""Contract tests with a fake pipeline: no paid APIs, models or Mongo required."""
import json
from io import BytesIO
from email.parser import BytesParser
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from backend.pipeline import WikonticPipeline, ROOT, normalize_triplet, response_sources
from backend.server import Handler, Jobs


class FakePipeline:
    def run(self, person, session, job_id, progress):
        progress("extracting", "Extracting")
        return {"person": person, "text": "Biography", "sources": [], "triplets": [],
                "highlightEntities": [], "extractedCount": 0, "truncated": False}


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.config = patch("backend.server.configuration_errors", return_value=[])
        self.config.start()
        self.server = SimpleNamespace(jobs=Jobs(FakePipeline()))

    def tearDown(self):
        self.server.jobs.pool.shutdown()
        self.config.stop()

    def request(self, path, body=None, cookie=None, origin=None):
        headers = {"Content-Type": "application/json", "Host": "localhost:8000"}
        if cookie:
            headers["Cookie"] = cookie
        if origin:
            headers["Origin"] = origin
        payload = json.dumps(body).encode() if body is not None else b""
        headers["Content-Length"] = str(len(payload))
        method = "POST" if body is not None else "GET"
        raw = (f"{method} {path} HTTP/1.0\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n").encode() + payload
        # Exercise the actual HTTP handler in memory, including parsing and headers.
        output = BytesIO()
        class Connection:
            def makefile(self, mode, *args):
                return BytesIO(raw)
            def sendall(self, data):
                output.write(data)
        Handler(Connection(), ("127.0.0.1", 12345), self.server)
        head, result = output.getvalue().split(b"\r\n\r\n", 1)
        status_line, header_lines = head.split(b"\r\n", 1)
        return int(status_line.split()[1]), BytesParser().parsebytes(header_lines), result

    def test_job_and_browser_session_isolation(self):
        status, headers, body = self.request("/api/person-search", {"person": "Ada Lovelace"})
        self.assertEqual(status, 202)
        cookie = headers["Set-Cookie"].split(";", 1)[0]
        self.assertIn("HttpOnly", headers["Set-Cookie"])
        job_id = json.loads(body)["id"]
        path = "/api/jobs/" + job_id
        for _ in range(30):
            status, _, body = self.request(path, cookie=cookie)
            job = json.loads(body)
            if job["status"] == "done":
                break
            time.sleep(.01)
        self.assertEqual(job["result"]["person"], "Ada Lovelace")
        self.assertNotIn("session", job)
        self.assertEqual(self.request(path)[0], 404)

    def test_validation_and_origin(self):
        for person in ["", "a", None, {}, "x" * 201, "Ada\nLovelace"]:
            self.assertEqual(self.request("/api/person-search", {"person": person})[0], 400)
        self.assertEqual(self.request("/api/person-search", {"person": "Ada"}, origin="https://other.test")[0], 403)

    def test_static_allowlist(self):
        for path in ["/", "/person.html", "/walkthrough.html", "/autoontic.html", "/ontology.html", "/ontology.html?corpus=bie", "/js/person.js", "/css/person.css", "/js/presentation.js", "/css/presentation.css"]:
            self.assertEqual(self.request(path)[0], 200)
        for path in ["/.env", "/backend/pipeline.py", "/js/../.env", "/js/%2e%2e/backend/server.py", "/assets/", "/README.md"]:
            self.assertEqual(self.request(path)[0], 404)

    def test_unconfigured_backend(self):
        with patch("backend.server.configuration_errors", return_value=["Missing search key"]):
            self.assertFalse(json.loads(self.request("/api/health")[2])["configured"])
            self.assertEqual(self.request("/api/person-search", {"person": "Ada"})[0], 503)

    def test_failure_does_not_expose_provider_secrets(self):
        def broken(*args):
            raise RuntimeError("secret-provider-key")
        self.server.jobs.pipeline.run = broken
        _, headers, body = self.request("/api/person-search", {"person": "Ada"})
        cookie = headers["Set-Cookie"].split(";", 1)[0]
        job_id = json.loads(body)["id"]
        for _ in range(30):
            _, _, body = self.request("/api/jobs/" + job_id, cookie=cookie)
            if json.loads(body)["status"] == "error":
                break
            time.sleep(.01)
        self.assertEqual(json.loads(body)["status"], "error")
        self.assertNotIn(b"secret-provider-key", body)


class PipelineTests(unittest.TestCase):
    def test_seed_uses_wikontic_entity_writer(self):
        from unittest.mock import Mock
        pipeline = WikonticPipeline(ROOT.parent / "Wikontic")
        marker = Mock()
        marker.find_one.return_value = None
        pipeline.db = {"demo_sessions": marker}
        pipeline.aligner = Mock(spec=["add_entity", "add_triplets"])

        pipeline.seed("session-a")

        pipeline.aligner.add_triplets.assert_called_once()
        triplets = pipeline.aligner.add_triplets.call_args.args[0]
        entities = {(t[side], t[side], t[side + "_type"], "session-a")
                    for t in triplets for side in ("subject", "object")}
        self.assertTrue(entities)
        calls = pipeline.aligner.add_entity.call_args_list
        self.assertEqual({call.args for call in calls}, entities)
        self.assertEqual(len(calls), len(entities))
        marker.update_one.assert_called_once_with(
            {"_id": "session-a"}, {"$set": {"seeded": True}}, upsert=True)

    def test_search_extract_and_connected_corpus_workflow(self):
        # Verify the adapter crosses the three external boundaries with session scope.
        from unittest.mock import MagicMock
        pipeline = WikonticPipeline(ROOT.parent / "Wikontic")
        pipeline.initialize = MagicMock()
        pipeline.seed = MagicMock()
        pipeline.extractor = MagicMock()
        pipeline.inference = MagicMock()
        final = [{"subject": "Ada", "object": "Charles", "relation": "knows"}]
        pipeline.inference.extract_triplets_with_ontology_filtering_and_add_to_db.return_value = ([], final, [], [])
        pipeline.db = MagicMock()
        pipeline.db["triplets"].find.return_value.limit.return_value = [
            {"_id": "existing", "subject": "Charles", "relation": "works at", "object": "University", "origin": "corpus"},
            {"_id": "new", **final[0]},
        ]
        response = MagicMock(output_text="Public biography with sources")
        response.model_dump.return_value = {"output": []}
        with patch("backend.pipeline.configuration_errors", return_value=[]), patch("openai.OpenAI") as client:
            client.return_value.__enter__.return_value.responses.create.return_value = response
            result = pipeline.run("Ada Lovelace", "session-a", "job-a", MagicMock())
        pipeline.seed.assert_called_once_with("session-a")
        pipeline.inference.extract_triplets_with_ontology_filtering_and_add_to_db.assert_called_once_with(
            text="Public biography with sources", sample_id="session-a", source_text_id="job-a")
        query = pipeline.db["triplets"].find.call_args.args[0]
        self.assertEqual(query["sample_id"], "session-a")
        self.assertEqual(set(query["$or"][0]["subject"]["$in"]), {"Ada", "Charles"})
        self.assertEqual(result["extractedCount"], 1)
        self.assertEqual(len(result["triplets"]), 2)
        self.assertEqual(result["triplets"][0]["origin"], "corpus")

    def test_triplet_normalization(self):
        result = normalize_triplet({"_id": 123, "subject": "Ada", "relation": "knows", "object": "Charles",
                                    "subject_type": "person", "qualifiers": [{"relation": "since", "object": 1833}]}, 0)
        self.assertEqual(result["id"], "123")
        self.assertEqual(result["subjectType"], "person")
        self.assertEqual(result["qualifiers"][0]["object"], "1833")

    def test_citations_are_deduplicated_and_url_schemes_checked(self):
        class Response:
            def model_dump(self):
                annotations = [{"type": "url_citation", "url": "https://example.org", "title": "Source"},
                               {"type": "url_citation", "url": "https://example.org", "title": "Source"},
                               {"type": "url_citation", "url": "javascript:alert(1)"}]
                return {"output": [{"content": [{"annotations": annotations}]}]}
        self.assertEqual(response_sources(Response()), [{"url": "https://example.org", "title": "Source"}])


if __name__ == "__main__":
    unittest.main()

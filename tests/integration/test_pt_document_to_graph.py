"""Document → checkpointed induction → two parseable graphs, without network I/O."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from antlr4 import CommonTokenStream, InputStream
from antlr4.error.ErrorListener import ErrorListener
from antlr4_cypher.CypherLexer import CypherLexer
from antlr4_cypher.CypherParser import CypherParser
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import OWL, RDF, RDFS

from scripts.export import export_kg_formats
from scripts.benchmarks.mine import extract_triplets
from src.ontodisco.core import checkpoints, pipeline
from src.ontodisco.dedup.dedup_base import ContrieverEmbedder
from src.ontodisco.llm.openai_utils import LLMTripletExtractor


class _RejectSyntaxError(ErrorListener):
    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        pytest.fail(f"Cypher syntax error at {line}:{column}: {msg}")


def _validate_cypher(statement):
    listener = _RejectSyntaxError()
    lexer = CypherLexer(InputStream(statement))
    lexer.removeErrorListeners()
    lexer.addErrorListener(listener)
    parser = CypherParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(listener)
    parser.script()  # consumes the statement including its terminator and EOF


def test_pt_document_to_graph(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    config_path = root / "configs/pt_aneel/pt.yaml"
    config = pipeline.load_config(config_path)
    config.input_path = str(tmp_path / "predictions.jsonl")
    config.output_dir = str(tmp_path / "out")

    active, passive = "Ana dirigiu Luz em 1903.", "Luz foi dirigido por Ana em 1911."
    text = active + "\n\n" + passive
    docs = tmp_path / "docs.json"
    docs.write_text(json.dumps([{"id": "cinema", "topic": "cinema", "content": text}]), encoding="utf-8")
    windows = []

    def completion(self, system_prompt, user_prompt):
        if system_prompt.startswith(self.prompts["triplet_extraction"]):
            if user_prompt.startswith("{"):
                message = json.loads(user_prompt)
                assert message["Context"] and message["Context"] in text
                body = message["Text"]
            else:
                body = user_prompt.removeprefix('Text: "').removesuffix('"')
            windows.append(body)
            assert body.strip() in (active, passive)
            forward = body.strip() == active
            return {"triplets": [{
                "subject": "Ana" if forward else "Luz", "subject_type": "pessoa" if forward else "filme",
                "relation": "dirigiu" if forward else "foi dirigido por",
                "object": "Luz" if forward else "Ana", "object_type": "filme" if forward else "pessoa",
                "qualifiers": [{"relation": "em", "object": "1903" if forward else "1911", "object_type": "ano"}],
            }]}
        if system_prompt == self.prompts["cluster_relations"]:
            assert "dirigiu" in user_prompt and "foi dirigido por" in user_prompt
            return {"groups": [{"canonical_label": "dirigiu", "members": ["dirigiu", "foi dirigido por"]}]}
        if system_prompt == self.prompts["relation_direction"]:
            return {"labels": {"dirigiu": "forward", "foi dirigido por": "inverted"}}
        if system_prompt == self.prompts["hierarchy_parent_check"]:
            return {"parent": None}
        if system_prompt == self.prompts["hierarchy_child_check"]:
            return {"children": []}
        pytest.fail("unexpected model prompt: " + system_prompt[:60])

    def embed(self, texts, batch_size=64):
        vectors = []
        for label in texts:
            if label == "foi dirigido por":
                label = "dirigiu"
            vector = np.array(list(hashlib.sha512(label.encode()).digest()), dtype=float) - 127.5
            vectors.append(vector / np.linalg.norm(vector))
        return np.array(vectors)

    monkeypatch.setattr(LLMTripletExtractor, "get_completion", completion)
    monkeypatch.setattr(ContrieverEmbedder, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(ContrieverEmbedder, "embed", embed)
    args = ["--config", str(config_path), "--essays", str(docs), "--output", config.input_path,
            "--max-chars", "42", "--overlap-chars", "6"]
    assert extract_triplets.main(args) == 0
    assert "".join(windows) == text
    assert extract_triplets.main(args) == 0
    assert len(windows) == 2  # both chunks remained complete across driver invocations

    pipeline.run_pipeline(config)
    run = Path(config.output_dir) / "checkpoints/run_1"
    run_id = checkpoints.load(run, "run_uuid")
    directions = checkpoints.load(run, "relation_directions")
    relation, = [r for r, forms in directions.items() if forms.get("foi dirigido por") == "inverted"]
    monkeypatch.setattr(sys, "argv", ["export", "--run", "1", "--output-dir", config.output_dir,
                                      "--triplets", config.input_path])
    export_kg_formats.main()

    rdf = Graph().parse(run / "ontology.ttl", format="turtle")
    ns = {k: Namespace(v) for k, v in rdf.namespaces()}
    a = ns["autoontic"]
    predicate = ns["rel"][relation]
    assert (predicate, RDF.type, OWL.ObjectProperty) in rdf
    ana, film = next(rdf.subject_objects(predicate))
    assert set(rdf.subject_objects(predicate)) == {(ana, film)}
    assert [str(rdf.value(n, RDFS.label)).casefold() for n in (ana, film)] == ["ana", "luz"]
    assert list(rdf.objects(predicate, a.signature))
    assert any(rdf.objects(None, RDFS.subClassOf))  # includes the real PT seed hierarchy
    evidence = {}
    for occ in rdf.subjects(RDF.type, a.Occurrence):
        source = json.loads(rdf.value(occ, a.sourceJson))
        assert source["source_essay_id"] == "cinema"
        body = text[source["source_char_start"]:source["source_char_end"]].strip()
        assert rdf.value(occ, a.subject) == ana and rdf.value(occ, a.object) == film
        qualifier, = rdf.objects(occ, a.qualifier)
        evidence[source["source_chunk_id"]] = (body, str(rdf.value(occ, a.direction)),
                                               str(rdf.value(qualifier, a.rawObject)))
    assert evidence == {"cinema::0": (active, "forward", "1903"),
                        "cinema::1": (passive, "inverted", "1911")}

    statements = (run / "graph.cypher").read_text(encoding="utf-8").splitlines()
    for statement in statements:
        _validate_cypher(statement)
        assert f"run_id: '{run_id}'" in statement
    fact, = [s for s in statements if "[e:RELATED " in s]
    subj_id, obj_id = (str(n).rsplit("/", 1)[1] for n in (ana, film))
    assert f"id: '{subj_id}'" in fact.split(", (o:Entity")[0]
    assert f"id: '{obj_id}'" in fact.split(", (o:Entity")[1] and f"relation_id: '{relation}'" in fact
    assert sum("[:QUALIFIER]" in s for s in statements) == 2
    assert sum("[:HAS_SIGNATURE]" in s for s in statements) >= 1

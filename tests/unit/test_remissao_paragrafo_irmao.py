"""D14: "o § 6º" with no article resolves to the paragraph of the same article. No model.
Text: literal REN 1.000/2021, art. 96, §§ 7º-8º, from tests/fixtures/regression/chunks_casos.jsonl."""

import json
from pathlib import Path
from types import SimpleNamespace

from src.ontodisco.chunking.chunker import remissoes

REN = SimpleNamespace(familia="REN", modulo=None)
CTX = {"doc": "REN 1.000/2021", "artigo": "Art. 96"}


def _texto(chunk_id):
    for line in (Path(__file__).resolve().parents[1] / "fixtures/regression/chunks_casos.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        if c["chunk_id"] == chunk_id:
            return c["texto"]
    raise KeyError(chunk_id)


def test_art96_par7_remete_ao_par6():
    texto = _texto("REN_1000_2021-12-07::art-96-7o-a-8o::1")
    assert texto.startswith("§ 7º A obrigação de que trata o § 6º")
    out = remissoes(texto, REN, CTX)
    assert "REN 1.000/2021, art. 96, § 6º" in out
    assert "REN 1.000/2021, art. 96, § 7º" not in out and "REN 1.000/2021, art. 96, § 8º" not in out  # own labels


def test_outros_casos_nao_mudam():
    assert remissoes("conforme o § 2º do art. 5º", REN, CTX) == ["REN 1.000/2021, art. 5º, § 2º", "REN 1.000/2021, art. 5º"]
    assert remissoes("nos termos do § 2º da Lei nº 10.438", REN, CTX) == ["Lei nº 10.438"]
    assert remissoes("Texto §§ 1º e 2º", REN, CTX) == []
    assert remissoes("o § 6º", REN, {"doc": "X"}) == ["não resolvida: § 6º"]
    assert remissoes("o disposto nos § 5º e § 6º do Art. 162", REN, CTX) == ["REN 1.000/2021, art. 162"]
    assert not any("§" in r for r in remissoes("conforme arts. 179, §1º e §2º e art. 291", REN, CTX))
    assert not any("§" in r for r in remissoes("compartilham. § 4º O rateio", REN, CTX))

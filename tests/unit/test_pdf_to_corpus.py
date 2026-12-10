"""PDF → corpus conversion: cleaning, structure breaks, version policy (no PDFs needed)."""

import json
import shutil
from pathlib import Path

import pytest

from src.ontodisco.corpus import pdf_to_corpus as conv
from src.ontodisco.paths import RAW_DIR
from src.ontodisco.core.text_chunk import iter_chunks


_WORDS = ["zero", "um", "dois", "três", "quatro", "cinco"]


def _pages(n, body):
    filler = "\n".join(f"Linha {'x' * k} distinta da página" for k in range(1, 5))
    return [f"AGÊNCIA NACIONAL DE ENERGIA ELÉTRICA\nCabeçalho {i}/{n}\n{body} {_WORDS[i]}\n{filler}\n{i}"
            for i in range(1, n + 1)]


def test_running_headers_and_page_numbers_are_removed():
    text = conv.clean_pages(_pages(5, "Conteúdo da página"))
    assert "AGÊNCIA NACIONAL" not in text
    assert "Cabeçalho" not in text  # numbered header recognized despite changing digits
    assert all(f"Conteúdo da página {_WORDS[i]}" in text for i in range(1, 6))
    assert not any(line.strip().isdigit() for line in text.splitlines())


def test_short_documents_and_pages_keep_their_edges():
    assert "AGÊNCIA" in conv.clean_pages(_pages(2, "x"))
    short = [f"Conteúdo {i}\nfim" for i in range(5)]  # too short to have headers
    assert conv.clean_pages(short).count("Conteúdo") == 5


def test_structure_breaks_leaders_and_hyphenation():
    raw = ("resolve: Art. 1º Fica aprovado. § 1º A distribuidora deve infor-\nmar. "
           "nos §§ 1º e 2º do art. 5º. Seção II Das tarifas Art. 13............. texto\n"
           "26. Indicadores individuais.\n26.1. Os indicadores DRP e DRC.")
    out = conv.normalize_structure(raw)
    assert "resolve:\n\nArt. 1º Fica aprovado.\n\n§ 1º A distribuidora deve informar." in out
    assert "§§ 1º e 2º do art. 5º." in out  # references are not split
    assert "\n\nSeção II Das tarifas\n\nArt. 13 … texto" in out
    assert "\n\n26. Indicadores individuais.\n\n26.1. Os indicadores" in out
    assert "\n\n\n" not in out


def test_chunker_breaks_between_articles():
    text = conv.normalize_structure(" ".join(f"Art. {i}º " + "palavra " * 30 for i in range(1, 8)))
    for chunk in list(iter_chunks(text, 600, 0))[:-1]:
        assert chunk.body.endswith("\n\n")


# Newest amending act each file cites, as in data/raw/: the unsuffixed
# Módulo 8 and v14 both cite REN 1.147/2025; v13's text cites none.
_ACTS = {"prodist_modulo_8": (2025, 1147), "prodist_modulo_8_v13": None, "prodist_modulo_8_v14": (2025, 1147)}


@pytest.mark.parametrize("names,policy,acts,expected", [
    # Same newest act: the content cannot order them, both are kept (v13 is dropped).
    (["prodist_modulo_8", "prodist_modulo_8_v13", "prodist_modulo_8_v14", "ren_1095_2024"], "latest", _ACTS,
     ["prodist_modulo_8", "prodist_modulo_8_v14", "ren_1095_2024"]),
    (["prodist_modulo_8", "prodist_modulo_8_v14"], "latest", {**_ACTS, "prodist_modulo_8": (2026, 1162)},
     ["prodist_modulo_8"]),
    (["prodist_modulo_8", "prodist_modulo_8_v14"], "latest", {**_ACTS, "prodist_modulo_8": (2023, 1059)},
     ["prodist_modulo_8_v14"]),
    # No evidence: never guess.
    (["prodist_modulo_8", "prodist_modulo_8_v14"], "latest", {}, ["prodist_modulo_8", "prodist_modulo_8_v14"]),
    (["prodist_modulo_8_v13", "prodist_modulo_8_v14"], "latest", {}, ["prodist_modulo_8_v14"]),
    (["prodist_modulo_8", "prodist_modulo_8_v13"], "all", {}, ["prodist_modulo_8", "prodist_modulo_8_v13"]),
])
def test_version_policy(names, policy, acts, expected):
    sources = [conv.parse_source(Path(f"{n}.pdf")) for n in names]
    selected = conv.select_versions(sources, policy, lambda s: acts.get(s.doc_id))
    assert [s.doc_id for s in selected] == expected


def test_unsuffixed_file_has_unknown_version():
    assert conv.parse_source(Path("prodist_modulo_8.pdf")).version is None
    # dated and undated notes both count
    assert conv.latest_amendment("x (Redação dada pela REN ANEEL 1.095, de 18.06.2024) y "
                                 "(Redação dada pela Resolução Normativa nº 1147/2025)") == (2025, 1147)
    assert conv.latest_amendment("(Incluído pela REN ANEEL 1147, de 09.12.2025)") == (2025, 1147)
    assert conv.latest_amendment("sem notas") is None


def test_topics():
    assert conv.topic_for(conv.parse_source(Path("prodist_modulo_8_v14.pdf"))) == "PRODIST Módulo 8 (revisão 14)"
    assert conv.topic_for(conv.parse_source(Path("ren_1000_2021_consolidada.pdf"))) == \
        "Resolução Normativa ANEEL nº 1000 (2021 consolidada)"


def test_build_corpus_record_shape(monkeypatch, tmp_path):
    monkeypatch.setattr(conv, "pdf_pages", lambda path, exe="pdftotext": _pages(4, "Art. 1º Texto."))
    (tmp_path / "ren_1_2020.pdf").write_bytes(b"%PDF")
    (out,) = conv.build_corpus([conv.parse_source(tmp_path / "ren_1_2020.pdf")])
    assert set(out) == {"id", "topic", "content", "source_file", "family", "version"}
    assert out["id"] == "ren_1_2020" and out["version"] is None and "Art. 1º Texto. um" in out["content"]


@pytest.mark.skipif(shutil.which("pdftotext") is None or not (RAW_DIR / "ren_1095_2024.pdf").exists(),
                    reason="needs poppler and the ANEEL sample PDFs")
def test_real_pdf_end_to_end(tmp_path):
    out = tmp_path / "docs.json"
    assert conv.main(["--input", str(RAW_DIR / "ren_1095_2024.pdf"), "--output", str(out)]) == 0
    (doc,) = json.loads(out.read_text(encoding="utf-8"))
    assert "\n\nArt. 2º" in doc["content"] and "Art. 15." in doc["content"]


@pytest.mark.parametrize("raw,expected", [
    ("conforme o § 2º deste artigo, e o Art. 5º da Lei.", "conforme o § 2º deste artigo, e o Art. 5º da Lei."),
    ('alterações: "Art. 659-A Texto.', 'alterações:\n\n"Art. 659-A Texto.'),
    ("instalações Art. 2º A Resolução", "instalações\n\nArt. 2º A Resolução"),
    ("na Seção II deste Capítulo. Seção III Das tarifas", "na Seção II deste Capítulo.\n\nSeção III Das tarifas"),
])
def test_cross_references_stay_inline(raw, expected):
    assert conv.normalize_structure(raw) == expected


def test_unreadable_pdf_is_skipped(monkeypatch, tmp_path):
    import subprocess

    def pages(path, exe="pdftotext"):
        if path.name.startswith("bad"):
            raise subprocess.CalledProcessError(1, exe)
        return _pages(4, "Art. 1º Texto.")

    monkeypatch.setattr(conv, "pdf_pages", pages)
    failed = []
    records = conv.build_corpus([conv.parse_source(tmp_path / n) for n in ("bad_1.pdf", "ren_2_2020.pdf")],
                                failed=failed)
    assert [r["id"] for r in records] == ["ren_2_2020"] and [f.name for f in failed] == ["bad_1.pdf"]

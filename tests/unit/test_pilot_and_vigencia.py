"""Corpus scope (only the latest revision) and the pilot checklist (laudo pt_aneel_rag, itens 1 e 2)."""

from scripts.tools.pilot_checklist import log_clusters
from src.ontodisco.chunking.to_corpus import latest_revision_ids


def test_latest_revision_per_document_handles_retifications_and_rens():
    ids = [
        "PRODIST_M06_r06_2013-04-05", "PRODIST_M06_r12_2016-07-18",
        "PRODIST_M07_r04_2015-04-22", "PRODIST_M07_r05-ret1_2018-01-22",
        "PRODIST_M03_r04-ret1_2012-05-08", "PRODIST_M03_r04-ret2_2012-09-20",
        "PRORET_S10.2_v1.0_2012-02-01", "PRORET_S10.2_v1.1_2012-07-06",
        "REN_1000_2021-12-07", "REN_1095_2024-06-18",
    ]
    assert latest_revision_ids(ids) == {
        "PRODIST_M06_r12_2016-07-18", "PRODIST_M07_r05-ret1_2018-01-22", "PRODIST_M03_r04-ret2_2012-09-20",
        "PRORET_S10.2_v1.1_2012-07-06", "REN_1000_2021-12-07", "REN_1095_2024-06-18",
    }


def test_log_clusters_counts_oversized_and_skipped_stitching(tmp_path):
    log = tmp_path / "p.log"
    log.write_text(
        "W Cluster 0: size 166 over max_cluster_size=40, split into 5 sub-batches -> 132 surviving "
        "sub-groups, which itself exceeds max_cluster_size -- skipping stitching, keeping sub-groups separate\n"
        "W Cluster 3: size 50 over max_cluster_size=40, split into 2 sub-batches\n"
        "I unrelated\n", encoding="utf-8")
    assert log_clusters(log) == {"oversized": 2, "skipped_stitching": 1}


# ── Seed roots in the checklist (revisão das correções) ──────────────────────

import pickle
from types import SimpleNamespace as _NS

from scripts.tools.pilot_checklist import main as pilot_main


def _write_run(run, type_labels, edges, roots, seed_yaml, seed_text):
    run.mkdir(parents=True, exist_ok=True)
    types = {tid: _NS(canonical_label=lab) for tid, lab in type_labels.items()}
    with open(run / "type_dedup.pkl", "wb") as f:
        pickle.dump(_NS(types=types), f)
    hierarchy = _NS(edges=[_NS(child_type_id=c, parent_type_id=p, is_seed=s) for c, p, s in edges],
                    roots=roots, parents={c: [p] for c, p, _ in edges})
    with open(run / "hierarchy_induction.pkl", "wb") as f:
        pickle.dump(_NS(hierarchy=hierarchy, synthesized_types=[]), f)
    seed_yaml.write_text(seed_text, encoding="utf-8")


def test_seed_root_adopted_under_a_plural_corpus_label_is_found(tmp_path, capsys):
    run, seed = tmp_path / "run_1", tmp_path / "seed.yaml"
    _write_run(run, {"type_0": "qualidades", "type_1": "cor", "type_2": "objeto", "type_3": "mesa"},
               [("type_1", "type_0", False), ("type_3", "type_2", False)], ["type_0", "type_2"],
               seed, "seed_roots:\n  - Qualidade\n  - label: Objeto físico\n    aliases: [objeto]\n")
    pilot_main(["--run", str(run), "--seed", str(seed)])
    out = capsys.readouterr().out
    assert "[PASS] Raízes da semente no topo: todas são raízes" in out, out


def test_missing_seed_root_fails_instead_of_passing_silently(tmp_path, capsys):
    run, seed = tmp_path / "run_1", tmp_path / "seed.yaml"
    _write_run(run, {"type_0": "cor", "type_1": "mesa"}, [], ["type_0", "type_1"],
               seed, "seed_roots:\n  - Qualidade\n")
    assert pilot_main(["--run", str(run), "--seed", str(seed)]) == 1
    assert "ausentes na hierarquia: Qualidade" in capsys.readouterr().out


def test_checklist_without_hierarchy_checkpoint_fails_cleanly(tmp_path, capsys):
    (tmp_path / "run_1").mkdir()
    assert pilot_main(["--run", str(tmp_path / "run_1")]) == 1
    assert "não existe" in capsys.readouterr().out


def test_latest_revision_is_deterministic_when_a_base_also_appears_bare():
    ids = ["PRODIST_M06", "PRODIST_M06_r12_2016-07-18", "PRODIST_M06_r06_2013-04-05"]
    for _ in range(3):
        assert latest_revision_ids(list(reversed(ids))) == {"PRODIST_M06_r12_2016-07-18"}

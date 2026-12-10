"""One-off migration of the pre-2026-12 data layout to data/{raw,interim,processed,annotation}, logs/ and output/runs/.

Usage: python scripts/tools/migrar_layout_dados.py <repo_root> [--dry]. Never overwrites; writes logs/reorg_moves.tsv.
"""
import shutil, sys
from pathlib import Path
R = Path(sys.argv[1]); dry = "--dry" in sys.argv
M = []
def mv(src, dst):
    s, d = R/src, R/dst
    if not s.exists(): return
    if d.exists(): sys.exit(f"DESTINO EXISTE: {dst}")
    M.append((src, dst))
    if not dry:
        d.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(s), str(d))
def corpus(prefix, name, files):
    for f, stage, new in files:
        mv(f"{prefix}{f}", f"data/{stage}/{name}/{new}" if stage in ("interim","processed") else f"{stage}/{name}/{new}")
AUD = ["campos_nulos.json","fidelidade.json","paginas_sem_ocr.json","tabelas.json"]
TRI = [("triplets.raw.jsonl","interim","triplets.raw.jsonl"),("triplets.raw.jsonl.state.sqlite3","interim","triplets.raw.jsonl.state.sqlite3"),
       ("triplets.jsonl","processed","triplets.jsonl"),("triplets.jsonl.groundedness-cache.jsonl","processed","triplets.jsonl.groundedness-cache.jsonl"),
       ("triplets.rejected.jsonl","processed","triplets.rejected.jsonl"),("triplets.remissoes.jsonl","processed","triplets.remissoes.jsonl")]
# insumos brutos
for p in sorted((R/"nos-fontes").glob("*")): mv(f"nos-fontes/{p.name}", f"data/raw/{p.name}")
# pilotos (já por corpus)
for c in ["pilot","pilot_d14","pilot_legacy_marcado","pilot_normativo"]:
    corpus(f"data/{c}/", c, [("chunks.jsonl","interim","chunks.jsonl"),("docs_struct.json","interim","docs_struct.json")]+TRI
           +[(a,"output/audit",a) for a in AUD+["checklist.txt","diagnose.txt"]])
    for p in sorted((R/f"data/{c}").glob("*.log")): mv(f"data/{c}/{p.name}", f"logs/{c}/{p.name}")
# corpora planos em data/
for pre, name in [("pt_aneel_rag_","pt_aneel_rag"),("pt_aneel_","pt_aneel"),("probe_3500.","probe_3500")]:
    corpus(f"data/{pre}", name, [(t.replace("triplets.",""),s,n) for t,s,n in TRI] if pre.endswith(".") else
           [(t.replace("triplets.","triplets."),s,n) for t,s,n in TRI])
corpus("data/pt_aneel_rag_", "pt_aneel_rag", [("chunks.jsonl","interim","chunks.jsonl"),("docs_struct.json","interim","docs_struct.json"),
       ("vigente_docs_struct.json","interim","docs_struct_vigente.json")])
mv("data/pt_aneel_docs.json","data/interim/pt_aneel/docs.json")
mv("data/pt_aneel_probe_docs.json","data/interim/probe_3500/docs.json")
mv("data/pt_aneel_probe_3500.yaml","configs/pt_aneel/probe_3500.yaml")
for p in sorted((R/"data").glob("probe_*.log")): mv(f"data/{p.name}", f"logs/probe_3500/{p.name.removeprefix('probe_')}")
for p in sorted((R/"data").glob("rag_*.log")): mv(f"data/{p.name}", f"logs/pt_aneel_rag/{p.name.removeprefix('rag_')}")
for p in sorted((R/"data").glob("*.log")): mv(f"data/{p.name}", f"logs/legado_data/{p.name}")
for a in AUD: mv(f"data/{a}", f"output/audit/legado_data/{a}")
# anotação
mv("data/pt_aneel_gold_template.json","data/annotation/pt_aneel_gold_template.json")
mv("data/gold/merge_sample.log","logs/annotation/merge_sample.log")
for p in sorted((R/"data/gold").glob("*")): mv(f"data/gold/{p.name}", f"data/annotation/{p.name}")
# saídas soltas na raiz
for p in sorted((R/"audit").glob("*")): mv(f"audit/{p.name}", f"output/audit/legado_raiz/{p.name}")
mv("15","output/audit/legado_raiz/orfao_15.jsonl")
# runs e logs em output/
for r in ["pt_aneel","pt_aneel_rag","pt_aneel_rag_pilot"]: mv(f"output/{r}", f"output/runs/{r}")
mv("output/audit/rag_md.log","logs/audit/rag_md.log"); mv("output/eval/fase5_definicoes.log","logs/eval/fase5_definicoes.log")
for d in sorted((R/"output/eval").glob("*/extract.log")): mv(str(d.relative_to(R)).replace("\\","/"), f"logs/eval/{d.parent.name}_extract.log")
for d in sorted((R/"output/eval/d06").glob("*/*.log")): mv(str(d.relative_to(R)).replace("\\","/"), f"logs/eval/d06_{d.parent.name}_{d.name}")
if not dry:
    (R/"logs").mkdir(exist_ok=True)
    with open(R/"logs/reorg_moves.tsv","a",encoding="utf-8") as f: f.writelines(f"{a}\t{b}\n" for a,b in M)
    for d in ["nos-fontes","audit","data/gold"]+[f"data/{c}" for c in ["pilot","pilot_d14","pilot_legacy_marcado","pilot_normativo"]]:
        if (R/d).exists() and not any((R/d).iterdir()): (R/d).rmdir()
print(len(M), "movimentos"); [print(a,"->",b) for a,b in M]

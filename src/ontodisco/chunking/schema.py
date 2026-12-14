"""Chunk schema shared by the chunker, the audit and the tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

FAMILIAS = ("REN", "PRODIST", "PRORET")
TIPOS_BLOCO = ("texto", "tabela", "anexo", "nao_estruturado")
STATUS_VIGENCIA = ("vigente", "revogado", "redacao_alterada")


@dataclass
class RegulatoryChunk:
    chunk_id: str
    doc_id: str
    arquivo_fonte: str
    familia: str                 # REN | PRODIST | PRORET
    tipo_ato: str | None         # e.g. "Resolução Normativa" (for PRODIST: the act that approves it)
    numero: str | None           # as printed, e.g. "1.000"; None when the document has a placeholder
    ano: int | None
    modulo: str | None           # PRODIST: módulo; PRORET: submódulo ("2.1")
    versao: str | None           # never invented: file-name revision, DOU date or compilation date
    hierarquia: list[str] = field(default_factory=list)  # full heading texts, outermost first
    dispositivo: str | None = None
    tipo_bloco: str = "texto"    # texto | tabela | anexo | nao_estruturado
    breadcrumb: str = ""
    contexto: str = ""           # ancestors' enunciados / table caption+header (not source-owned)
    texto: str = ""              # source text owned by this chunk, in document order
    remissoes: list[str] = field(default_factory=list)
    status_vigencia: str = "vigente"
    pagina_inicio: int | None = None  # physical PDF page, 1-based (None for .md sources)
    pagina_fim: int | None = None
    n_tokens: int = 0            # tokens of texto_embedding() with the embedding tokenizer

    def __post_init__(self):
        if self.familia not in FAMILIAS:
            raise ValueError(f"familia inválida: {self.familia!r}")
        if self.tipo_bloco not in TIPOS_BLOCO:
            raise ValueError(f"tipo_bloco inválido: {self.tipo_bloco!r}")
        if self.status_vigencia not in STATUS_VIGENCIA:
            raise ValueError(f"status_vigencia inválido: {self.status_vigencia!r}")

    def ato_curto(self) -> str:
        """Short act name used in breadcrumbs and citations."""
        if self.familia == "PRORET":
            return f"PRORET Submódulo {self.modulo}" if self.modulo else "PRORET"
        if self.familia == "PRODIST":
            return f"PRODIST Módulo {self.modulo}" if self.modulo else "PRODIST"
        number = self.numero or "s/nº"
        return f"REN {number}/{self.ano}" if self.ano else f"REN {number}"

    def citacao(self) -> str:
        """Citation built only from this chunk's own fields."""
        parts = [self.ato_curto()]
        if self.familia in ("PRODIST", "PRORET"):
            parts[0] += f" (rev. {self.versao})" if self.versao else " (revisão não informada)"
            if self.tipo_ato and self.numero:
                parts.append(f"aprovado pela {self.tipo_ato} nº {self.numero}/{self.ano}")
        elif self.versao:
            parts[0] += f" ({self.versao})"
        if self.dispositivo:
            parts.append(self.dispositivo)
        if self.pagina_inicio:
            pages = (f"p. {self.pagina_inicio}" if self.pagina_fim in (None, self.pagina_inicio)
                     else f"p. {self.pagina_inicio}-{self.pagina_fim}")
            parts.append(pages)
        if self.status_vigencia != "vigente":
            parts.append({"revogado": "dispositivo revogado",
                          "redacao_alterada": "redação anterior (substituída)"}[self.status_vigencia])
        return ", ".join(parts)

    def texto_embedding(self) -> str:
        """What is embedded and shown to the reader: breadcrumb, context, text."""
        return "\n".join(p for p in (self.breadcrumb, self.contexto, self.texto) if p)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RegulatoryChunk":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

# Gramática dos ids ELI-like (§4.2, passo 2)

Ids estáveis para atos e dispositivos, inspirados no European Legislation Identifier (ELI), sem pretender
conformidade formal com ele. Gerados por `src/ontodisco/normative/remissoes.py` (`eli_remissao`, `eli_dispositivo`) e
usados nas triplas `remete a` e nos campos `*_eli`.

```
id        = ato [ "/" rotulos ] [ "/a/" rotulos ]        ; "/a/" separa os extremos de um intervalo
ato       = "ren/" ano "/" numero
          | "lei/" ano "/" numero
          | "decreto/" ano "/" numero
          | "prodist/mod_" modulo [ "/rev_" revisao ]
          | "proret/sub_" submodulo [ "/v_" versao ]
ano       = 4DIGIT | "sd"                                ; "sd": ano ausente na citação
numero    = 1*DIGIT                                      ; sem ponto de milhar: 1.000 -> 1000
rotulos   = rotulo *( "/" rotulo )
rotulo    = "art_" n | "par_" n | "par_unico" | "inc_" romano | "ali_" letra
          | "item_" n | "secao_" n | "tabela_" n | "caput"
n         = 1*( DIGIT | "_" | LOWER )                     ; "655-C" -> 655_c; "3.4.1" -> 3_4_1; ordinal sem "º"
```

Exemplos:

| Texto | id |
|---|---|
| REN 1.000/2021, art. 89, § 2º | `ren/2021/1000/art_89/par_2` |
| Lei nº 10.438/2002 | `lei/2002/10438` |
| PRODIST Módulo 8, item 2.1 (citado de outro módulo) | `prodist/mod_8/item_2_1` |
| chunk `REN_1000_2021-12-07::art-104-caput-a-2o::1` (Art. 104, caput a § 2º) | `ren/2021/1000/art_104/caput/a/par_2` |
| chunk do PRODIST Módulo 5, revisão 6, Seção 5.1 | `prodist/mod_5/rev_6/...` |

Regras:

- **Revisão de PRODIST/PRORET.** O id do dispositivo citante sempre carrega a revisão. O alvo da remissão só a
  carrega quando cita o próprio módulo (a revisão é então a do chunk citante). Uma remissão a outro módulo fica no
  nível da Obra, sem revisão, porque o texto não diz qual revisão é citada. [Decisão]
- **REN, lei e decreto** não levam versão no id. A versão de vigência (Expressão) é tratada na Fase 3.
- **Remissões "não resolvida: …"** do chunker não geram id nem tripla.
- **Autorremissão.** Um dispositivo que cita exatamente o próprio id não gera tripla. "art. 89" citado do § 6º do
  art. 89 gera, porque aponta o artigo inteiro.

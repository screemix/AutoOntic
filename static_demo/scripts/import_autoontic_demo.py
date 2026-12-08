"""Import the original AutoOnto animation scenes; keep their staging and timing.

Developer-only regeneration: python3 -B scripts/import_autoontic_demo.py
Requires BeautifulSoup, used only for translating/sanitizing the saved HTML.
The browser needs neither Python dependencies nor the sibling checkout.
"""
from pathlib import Path
import hashlib
import json
import re
from bs4 import BeautifulSoup, Comment

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "AutoOnto/demo_animation/index.html"
SCALE = 1.5
TRANSLATIONS = {
    "Raw text": "Исходный текст", "Extracted": "Извлечённый", "triplet": "триплет",
    "① Contriever embeddings": "Эмбеддинги Contriever", "② HDBSCAN clustering": "Кластеризация HDBSCAN",
    "③ LLM verifies the merge": "LLM подтверждает синонимичность", "separate cluster": "Отдельный кластер,",
    "(not merged)": "не относится к этому отношению.", "✓ merge": "✓ Объединить", "✓ synonym": "✓ Синонимы", "✗ split": "✗ Разделить",
    "canonical relation": "каноническое отношение", "canonical type": "канонический тип",
    "Same embed · cluster · verify": "Эмбеддинги → кластеризация → проверка синонимичности", "plus a hyponymy test": "Проверка общего и частного",
    "is every film a documentary film? no.": "Каждый film — documentary film? Нет.",
    "is-a — kept distinct, sent to hierarchy induction": "is-a — оставляем отдельным подтипом",
    "new type: war film": "Кандидат: war film", "parent check → film ✓": "Проверка родителя → film ✓",
    "child check ✓ — reattach both": "Проверка на дочерние типы ✓ — перенести оба типа",
    "5 siblings here — exceeds B=4": "5 дочерних ветвей, превышен порог B=4", "consolidate": "Консолидировать",
    "synthesized": "синтезирован",
    "Parent and child checks route or reattach; a branch past B candidates gets consolidated under a synthesized parent.": "Проверки определяют место кандидата и его детей. При превышении B создаётся общий родитель.",
    "Person · branch A": "Человек — ветвь A", "Film · branch B": "Фильм — ветвь B", "Location · branch C": "Место — ветвь C",
    "different branch — never even compared": "Разные ветви иерархии, не сравниваем разные типы", "forward": "прямое направление",
    "(inverted surface form)": "(обратная формулировка)", "direction resolved — same canonical relation as row above": "Направление исправлено — то же отношение, что сверху",
    "domain = Person · range = Film": "domain = Person → range = Film", "92%": "92% (пример)",
    "the result": "Результат", "An ontology-aware knowledge graph, straight from text.": "Онтология и граф знаний — из текста.",
    "type": "тип", "qualifier · point in time": "уточнение — год выхода фильма",
}
META = [
    ("Извлечение фактов", "", [(.0,"Исходный текст"),(.5,"Субъект: Christopher Nolan"),(1.,"Отношение: directed"),(1.5,"Объект: Oppenheimer"),(2.,"Извлечённые типы: Person и Biographical Film"),(2.7,"")]),
    ("Канонизация отношений", "",[(.2,"Эмбеддинги Contriever"),(1.6,"HDBSCAN: формируем группы кандидатов"),(3.,"LLM подтверждает синонимичность"),(3.1,"Объединить варианты режиссуры"),(3.2,"starred in — отдельный кластер, не относится к этому отношению"),(3.8,"Результат: каноническое отношение directed")]),
    ("Канонизация типов", "",[(.2,"Представления и кластеризация типов"),(1.,"Проверяем кандидатов одного кластера"),(2.,"movie и film — синонимы"),(2.7,"Результат объединения: film"),(3.3,"Каждый film — documentary film? Нет"),(4.1,"Разделить: documentary film остаётся самостоятельным типом"),(4.6,"")]),
    ("Типы складываются в иерархию", "",[(.1,"Новый кандидат: war film"),(1.4,"Проверка родителя: film ✓"),(2.4,"Проверка на дочерние типы: две военные темы ✓"),(3.,"Вставляем war film и переносим обе дочерние ветви"),(4.,"Пять дочерних ветвей превышают B=4"),(4.8,"Консолидировать ветви western и noir"),(5.5,"")]),
    ("Дедупликация сущностей", "",[(.1,"Разделяем сущности по ветвям типов"),(.8,"Сравниваем имена Нолана в совместимой ветви"),(2.,"Объединить: Christopher Nolan, Chris Nolan, C. Nolan"),(2.6,"Проверяем допустимость сравнения двух Paris"),(3.1,"Сравнение разных ветвей запрещено"),(3.4,"Не объединяем: Paris [person] и Paris [city]")]),
    ("Согласование направления отношений", "",[(.1,"Сигнатура: Person → directed → Film"),(.7,"Прямая формулировка: Nolan → Oppenheimer"),(2.2,"Обратная формулировка: was directed by"),(3.4,"Исправляем направление к тому же directed"),(4.,"Каноническое отношение: directed"),(4.8,"Одинаковое направление")]),
    ("Общий граф знаний с онтологией", "",[(.1,"Тип film"),(.5,"Подтип biographical film"),(1.,"Сущность Christopher Nolan"),(1.4,"Сущность Oppenheimer — фильм"),(1.8,"J. Robert Oppenheimer — отдельная сущность"),(2.,"Отношение directed"),(2.6,"Отношение about"),(3.3,"")]),
]

def main():
    raw = SOURCE.read_text()
    soup = BeautifulSoup(raw, "html.parser")
    scenes = []
    for index, (title, description, phases) in enumerate(META):
        source_id = f"scene-{index+1}"
        node = soup.find("section", id=source_id)
        assert node is not None
        for comment in node.find_all(string=lambda value: isinstance(value, Comment)):
            comment.extract()
        # Stage headings remain in the surrounding app; the original decision
        # labels, geometry, paths and reveal order stay inside the scene.
        for heading in node.select(":scope > .eyebrow"):
            heading.decompose()
        node["class"] = ["ao-scene", *[c for c in node.get("class",[]) if c != "scene"]]
        for text in list(node.find_all(string=True)):
            normalized = " ".join(str(text).split())
            if normalized in TRANSLATIONS:
                text.replace_with((" " if str(text)[:1].isspace() else "") + TRANSLATIONS[normalized] + (" " if str(text)[-1:].isspace() else ""))
        # User-facing refinements remain in this importer, so regeneration
        # cannot restore removed captions, connector strokes or result positions.
        remove_texts = {"is-a — оставляем отдельным подтипом", "Проверки определяют место кандидата и его детей. При превышении B создаётся общий родитель."}
        for element in list(node.find_all("div")):
            if " ".join(element.get_text(" ", strip=True).split()) in remove_texts:
                element.decompose()
        if index == 0:
            for wires in list(node.select("svg.wires")):
                wires.decompose()
            row = node.select_one(".type-row")
            labels = list(row.select("span"))
            entities = node.select(".triplet-row > .chip")
            for entity, label in zip(entities, labels):
                label.extract()
                label["class"] = ["entity-type-tag", "appear"]
                entity.append(label)
            row.decompose()
            node.select_one(".qual-line").decompose()
        if index == 4:
            for wire in list(node.select("svg.wires path:not(.dim)")):
                wire.decompose()
        if index in (1, 2):
            canonical = next(tag.parent for tag in node.select(".type-tag") if "каноническ" in tag.get_text())
            canonical["data-canonical-result"] = "relation" if index == 1 else "type"
            canonical["style"] = re.sub(r"top:[^;]+;", "top:56%;" if index == 1 else "top:60%;", canonical["style"])
            if index == 2:
                canonical["style"] = re.sub(r"left:[^;]+;", "left:48%;", canonical["style"])
                node.select_one("svg.wires path")["d"] = "M70,64 Q60,69 48,65.2"
        for element in node.select(".stamp, .bubble"):
            label = " ".join(element.get_text(" ", strip=True).split())
            for keyword, decision in [("Проверка родителя","parent-check"),("Проверка на дочерние типы","child-check"),("5 дочерних","branch-limit"),("Консолидировать","consolidate"),("Разделить","split"),("Синонимы","synonym"),("Объединить","merge"),("Разные ветви","no-comparison")]:
                if keyword in label:
                    element["data-decision"] = decision
                    break
        if index == 5:
            node.clear()
            direction = BeautifulSoup('\n<div class="direction-schema appear" style="left:50%;top:14%;--d:.1s;">Person <span>→ directed →</span> Film</div>\n<div class="direction-label appear" style="left:50%;top:28%;--d:.4s;">Direct form</div>\n<div class="chip appear" style="left:24%;top:38%;--d:.7s;">Christopher Nolan<span class="direction-type">Person</span></div>\n<div class="direction-predicate appear" style="left:50%;top:38%;--d:.7s;">directed →</div>\n<div class="chip appear" style="left:76%;top:38%;--d:.7s;">Oppenheimer<span class="direction-type">Film</span></div>\n<div class="direction-label appear" style="left:50%;top:52%;--d:1.2s;">Inverse form</div>\n<div class="chip direction-entity" style="--x0:24%;--x1:76%;--y0:64%;--y1:64%;--d:2.2s;">Oppenheimer<span class="direction-type">Film</span></div>\n<div class="chip direction-entity" style="--x0:76%;--x1:24%;--y0:64%;--y1:64%;--d:2.2s;">Christopher Nolan<span class="direction-type">Person</span></div>\n<div class="direction-old" style="left:50%;top:64%;--vd:2.2s;">was directed by →</div>\n<div class="direction-predicate appear" style="left:50%;top:64%;--d:3.4s;">directed →</div>\n<div class="direction-result appear" style="left:50%;top:84%;--d:4.8s;">Одно отношение, одно направление</div>\n', "html.parser")
            for child in list(direction.contents):
                node.append(child)
        for element in node.find_all(style=True):
            element["style"] = re.sub(r"(--(?:d|vd|rd|td):)\s*([\d.]+)s", lambda m:f"{m[1]}{float(m[2])*SCALE:g}s", element["style"])
        # The source's bare ellipses describe cluster outlines. Give them an
        # SVG viewport so those boundaries actually render in HTML browsers.
        for ellipse in list(node.find_all("ellipse")):
            wrapper = soup.new_tag("svg", attrs={"class":"cluster-boundary","viewBox":"0 0 100 100","preserveAspectRatio":"none","aria-hidden":"true"})
            ellipse.wrap(wrapper)
        if index == 2:
            result = node.find_all(class_="drift")[-1]
            result["class"].append("split-result")
        if index == 6:
            node.find(class_="finale").decompose()
            labels = node.find_all(class_="chainlabel")
            labels[0].string = "directed"
            qualifier = soup.new_tag("div", attrs={"class":"final-qualifier appear","style":"left:50%; top:72%; --d:4.2s;","data-qualifier-for":"film"})
            qualifier.string = "Год выхода фильма: 2023"
            node.append(qualifier)
        scenes.append({"sourceId":source_id,"title":title,"description":description,
                       "phases":[{"at":round(at*SCALE*1000),"text":text} for at,text in phases],"markup":str(node),
                       "outcome":"",
                       "duration":int([6.8,6.8,6.8,7.8,5.8,5.8,5.2][index]*SCALE*1000)})
    result={"source":"../AutoOnto/demo_animation/index.html","sourceSha256":hashlib.sha256(raw.encode()).hexdigest(),"timingScale":SCALE,"scenes":scenes}
    target=ROOT / "js/autoontic-data.js"
    target.write_text("// Generated directly from the original AutoOnto demo by scripts/import_autoontic_demo.py.\nwindow.AutoOnticDemo = "+json.dumps(result,ensure_ascii=False,separators=(",",":"))+";\n")
    print(f"Imported {len(scenes)} original scenes, {sum(len(scene['phases']) for scene in scenes)} substages")
if __name__ == "__main__":
    main()

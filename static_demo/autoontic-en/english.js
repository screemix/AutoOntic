(() => {
  "use strict";
  const messages = {
    "Начать раздел AutoOntic заново": "Restart walkthrough",
    "Следующий этап": "Next stage",
    "Отношение": "Relation",
    "Сила": "Strength",
    "Ограничения не найдены. Измените запрос или фильтры.": "No constraints match. Adjust your search or filters.",
    "Этот корпус не найден. Выберите один из доступных корпусов.": "This corpus could not be found. Choose one of the available corpora.",
    "AutoOntic — выбор корпуса": "AutoOntic examples",
    "Открыть онтологию": "Open ontology",
    "Ограничения ": "Constraints for ",
    "Свернуть ": "Collapse ",
    "Развернуть ": "Expand ",
    "Типы не найдены.": "No matching types.",
    "Для выбранных типов сущности не найдены.": "There are no entities for the selected types.",
    "Показана часть подграфа. Уточните выбор или увеличьте лимит.": "The graph reached the node limit. Refine the selection or raise the limit to see more.",
    "Снять выбор: ": "Deselect ",
    "Уточнение": "Qualifier",
    "Источник: ": "Source: ",
    "Фрагмент": "Excerpt",
    "Задача": "Task",
    "Эссе": "Essay",
    "Тема": "Topic",
    "Документ": "Document",
    "Типы: ": "Types: ",
    "Связанные сущности других типов": "Related entities of other types",
    "Факт с уточнениями": "Fact with qualifiers",
    "Развёрнутая визуализация": "Expanded visualization",
    "Закрыть · Esc": "Close · Esc",
    "Развернуть ↗": "Expand",
    "Развернуть визуализацию": "Expand visualization",
    "{support} из {total} фактов отношения": "{support} of {total} facts for this relation",
    "Найдено {count}. Уточните запрос для остальных типов.": "Found {count} types. Refine your search to see more specific results."
  };
  const labels = {
    "Извлечение фактов": "Extract facts",
    "Исходный текст": "Source text",
    "Извлечённые триплеты": "Extracted triples",
    "Четыре триплета извлечены из исходного текста.": "Four triples extracted from the source text.",
    "Канонизация отношений": "Canonicalize relations",
    "Эмбеддинги Contriever": "Contriever embeddings",
    "HDBSCAN: формируем группы кандидатов": "HDBSCAN groups candidate relations",
    "Кластеризация HDBSCAN": "HDBSCAN clustering",
    "LLM подтверждает синонимичность": "The LLM checks for synonyms",
    "Объединить варианты режиссуры": "Merge variants of the directing relation",
    "starred in — отдельный кластер, не относится к этому отношению": "The relation “starred in” belongs to a separate cluster",
    "Отдельный кластер,": "Separate cluster.",
    "не относится к этому отношению.": "Keep this relation distinct.",
    "✓ Объединить": "✓ Merge",
    "Результат: каноническое отношение directed": "Use “directed” as the canonical relation",
    "каноническое отношение": "canonical relation",
    "Канонизация типов": "Canonicalize types",
    "Представления и кластеризация типов": "Embed and cluster types",
    "Проверяем кандидатов одного кластера": "Check candidates within one cluster",
    "movie и film — синонимы": "“Movie” and “film” are synonyms",
    "Результат объединения: film": "Merge under “film”",
    "Каждый film — documentary film? Нет": "Is every film a documentary film? No",
    "Каждый film — documentary film? Нет.": "Is every film a documentary film? No.",
    "Разделить: documentary film остаётся самостоятельным типом": "Keep “documentary film” as a distinct type",
    "Эмбеддинги → кластеризация → проверка синонимичности": "Embeddings → clustering → synonym check",
    "Проверка общего и частного": "Check for a subtype",
    "✓ Синонимы": "✓ Synonyms",
    "канонический тип": "canonical type",
    "✗ Разделить": "✗ Keep separate",
    "Типы складываются в иерархию": "Build a type hierarchy",
    "Новый кандидат: war film": "New candidate type: war film",
    "Проверка родителя: film ✓": "Parent check: film ✓",
    "Проверка на дочерние типы: две военные темы ✓": "Child check: two war-related types ✓",
    "Вставляем war film и переносим обе дочерние ветви": "Insert “war film” and move both branches under it",
    "Пять дочерних ветвей превышают B=4": "Five child branches exceed the limit of four",
    "Консолидировать ветви western и noir": "Consolidate “western” and “noir” under a common type",
    "Кандидат: war film": "Candidate: war film",
    "Проверка родителя → film ✓": "Parent check → film ✓",
    "Проверка на дочерние типы ✓ — перенести оба типа": "Child check ✓ Move both types",
    "5 дочерних ветвей, превышен порог B=4": "5 child branches exceed the limit of 4",
    "Консолидировать": "Consolidate",
    "синтезирован": "synthesized",
    "Дедупликация сущностей": "Deduplicate entities",
    "Разделяем сущности по ветвям иерархии: Человек, Фильм, Организация": "Group entities by the Person, Film, and Organization branches",
    "Сравниваем имена Нолана в совместимой ветви": "Compare Nolan’s names within the Person branch",
    "Объединить: Christopher Nolan, Chris Nolan, C. Nolan": "Merge Christopher Nolan, Chris Nolan, and C. Nolan",
    "Проверяем допустимость сравнения Oppenheimer [Film] и J. Robert Oppenheimer [Person]": "Check whether Oppenheimer [Film] and J. Robert Oppenheimer [Person] can be compared",
    "Сравнение разных ветвей запрещено": "Comparisons are limited to compatible branches",
    "Не объединяем: Oppenheimer [Film] и J. Robert Oppenheimer [Person] — разные ветви иерархии": "Keep Oppenheimer [Film] and J. Robert Oppenheimer [Person] separate because they belong to different branches",
    "Ветвь иерархии Человек": "Person branch",
    "Ветвь иерархии Фильм": "Film branch",
    "Ветвь иерархии Организация": "Organization branch",
    "Разные ветви иерархии, не сравниваем разные типы": "Different branches. Keep the entities separate.",
    "Согласование направления отношений": "Align relation direction",
    "Сигнатура: Person → directed → Film": "Signature: Person → directed → Film",
    "Прямая формулировка: Nolan → Oppenheimer": "Direct form: Nolan → Oppenheimer",
    "Обратная формулировка: was directed by": "Inverse form: was directed by",
    "Исправляем направление к тому же directed": "Reverse the inverse form to match “directed”",
    "Каноническое отношение: directed": "Canonical relation: directed",
    "Одинаковое направление": "Both forms now point in the same direction",
    "Одно отношение, одно направление": "One relation, one direction",
    "Общий граф знаний с онтологией": "Assemble the knowledge graph",
    "Тип film": "Type: film",
    "Подтип biographical film": "Subtype: biographical film",
    "Сущность Christopher Nolan": "Entity: Christopher Nolan",
    "Сущность Oppenheimer — фильм": "Entity: Oppenheimer (film)",
    "J. Robert Oppenheimer — отдельная сущность": "J. Robert Oppenheimer is a separate entity",
    "Отношение directed": "Relation: directed",
    "Отношение about": "Relation: about",
    "тип": "type",
    "Год выхода фильма: 2023": "Film release year: 2023",
    "Бизнес-досье": "Business dossiers",
    "Медицина — BIE": "Medicine (BIE)",
    "Общие знания — MINE": "General knowledge (MINE)",
    "Не размещены в иерархии": "Types outside the hierarchy",
    "Онтология": "Ontology",
    "Физическое лицо": "Person",
    "Юридическое лицо": "Legal entity",
    "Образовательная организация": "Educational institution",
    "Локация": "Location",
    "Контактные данные": "Contact information",
    "Email / Сообщение": "Email / message",
    "Телефон": "Telephone",
    "Веб-ресурс": "Web resource",
    "Сайт": "Website",
    "Профиль в соцсети": "Social media profile",
    "Должность": "Position",
    "Финансовый показатель": "Financial metric",
    "Денежная сумма": "Monetary amount",
    "Количество": "Quantity",
    "Идентификатор": "Identifier",
    "Дата": "Date",
    "Отрасль деятельности": "Industry",
    "Классификационный показатель": "Classification indicator",
    "Правовой статус": "Legal status",
    "Физ./Юр. лицо": "Person or legal entity",
    "Физ. лицо": "Person",
    "Юр. лицо": "Legal entity",
    "Email/Сообщение": "Email / message",
    "ДенежнаяСумма": "Monetary amount",
    "КлассификационныйПоказатель": "Classification indicator",
    "место регистрации": "Place of registration",
    "область деятельности": "Industry",
    "руководящий орган": "Governing body",
    "владелец": "Owner",
    "(оплаченный) уставный капитал": "Paid-in share capital",
    "размер команды на момент старта": "Initial team size",
    "доход на душу населения": "Per capita income",
    "операционные расходы": "Operating expenses",
    "ключевой показатель эффективности": "Key performance indicator",
    "активы под управлением": "Assets under management",
    "наличные средства": "Cash",
    "максимальный размер или ёмкость": "Maximum size or capacity",
    "число объектов": "Number of items",
    "статус ограничения доступа": "Access restriction status",
    "получатель": "Recipient",
    "онлайн-сервис": "Online service",
    "представитель": "Representative",
    "дата рождения": "Date of birth",
    "список номеров": "List of numbers",
    "родственник": "Relative",
    "место рождения": "Place of birth",
    "место жительства": "Place of residence",
    "учётная запись в социальных медиа": "Social media account",
    "занял место в": "Ranked in",
    "должность": "Position",
    "брат/сестра": "Sibling",
    "отец": "Father",
    "мать": "Mother",
    "креативный директор": "Creative director",
    "организационно-правовая форма": "Legal form",
    "оклад": "Salary",
    "ставка налога на доходы физических лиц": "Personal income tax rate",
    "продано единиц": "Units sold",
    "стоимость": "Cost",
    "получатель передачи": "Transfer recipient",
    "должность занимает": "Position held by",
    "учебное заведение": "Educational institution",
    "материнская организация (компания, учреждение)": "Parent organization",
    "генеральный директор": "Chief executive officer",
    "находится в пользовании у": "Used by",
    "менеджер/директор": "Manager or director",
    "число сотрудников": "Number of employees",
    "общая выручка": "Total revenue",
    "число членов": "Number of members",
    "уровень выше": "Next level up",
    "лига на уровень выше": "Next league up",
    "сотрудник организации": "Employee",
    "работодатель": "Employer",
    "супруг(а)": "Spouse",
    "момент времени": "Point in time",
    "год": "Year",
    "причина смерти": "Cause of death",
    "позиция": "Position",
    "сумма активов": "Total assets",
    "выручка": "Revenue",
    "чистая прибыль": "Net profit",
    "организация": "Organization",
    "начало": "Start",
    "конец": "End",
    "начало владения": "Start of ownership",
    "владелец с": "Owner since",
    "смерть": "Death",
    "совладелец": "Co-owner",
    "конец совместного владения": "End of joint ownership",
    "ИНН": "Tax ID",
    "момент начала": "Start time",
    "момент окончания": "End time",
    "год окончания": "End year",
    "дата начала владения": "Ownership start date",
    "иная трудовая деятельность": "Other employment",
    "валюта": "Currency",
    "степень": "Degree",
    "момент времени начала": "Start time",
    "место работы": "Workplace",
    "момент времени окончания": "End time",
    "владеет_долей": "Owns a stake in",
    "занимает_должность": "Holds position",
    "работал_в": "Worked at",
    "имеет_email": "Has email address",
    "адрес_регистрации": "Registration address",
    "регистрационный_номер": "Registration number",
    "место_жительства": "Place of residence",
    "место_рождения": "Place of birth",
    "численность_персонала": "Staff count",
    "операционные_расходы": "Operating expenses",
    "состоит_в_родстве": "Is related to",
    "обучался_в": "Studied at",
    "материнская_организация": "Parent organization",
    "категория_предприятия": "Enterprise category",
    "дата_рождения": "Date of birth",
    "уровень_в_корпоративной_иерархии": "Corporate hierarchy level"
  };

  function lookup(dictionary, text) {
    return Object.hasOwn(dictionary, text) ? dictionary[text] : text;
  }

  function translate(text, values = {}) {
    return lookup(messages, text).replace(/\{(\w+)\}/g, (_, key) => values[key]);
  }

  function label(text) {
    return lookup(labels, text);
  }

  function localizeHierarchy(node) {
    node.label = label(node.label);
    if (node.children) node.children.forEach(localizeHierarchy);
  }

  if (window.AutoOnticDemo) {
    for (const scene of window.AutoOnticDemo.scenes) {
      scene.title = label(scene.title);
      scene.description = label(scene.description);
      for (const phase of scene.phases) phase.text = label(phase.text);
      // Translate text between tags without touching SVG geometry or scene selectors.
      scene.markup = scene.markup.replace(/>([^<>]+)</g, (_, text) => {
        const value = text.trim();
        return '>' + (value ? text.replace(value, label(value)) : text) + '<';
      });
    }
  }

  if (window.ONTOLOGY_DATA) {
    for (const corpus of Object.values(window.ONTOLOGY_DATA)) {
      corpus.title = label(corpus.title);
      localizeHierarchy(corpus.hierarchyTree);
      for (const constraint of corpus.constraints) {
        constraint.relation = label(constraint.relation);
        constraint.domain = label(constraint.domain);
        constraint.range = label(constraint.range);
      }
      for (const edge of corpus.graph.edges) {
        edge.label = label(edge.label);
        for (const qualifier of edge.qualifiers || []) {
          if (qualifier.relation) qualifier.relation = label(qualifier.relation);
          if (qualifier.relationLabel) qualifier.relationLabel = label(qualifier.relationLabel);
        }
      }
    }
  }

  window.AutoOnticEnglish = { translate };
})();

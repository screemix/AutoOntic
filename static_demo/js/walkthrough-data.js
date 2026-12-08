// Adapted from ../Wikontic/wikontic-demo-animation/src/data/animation{1,2,3}.ts.
// Source passages are explicit here so every displayed graph edge is traceable.
(function () {
  "use strict";
  const chapters = [
    { title: "Из текста — в граф знаний", start: 0, end: 3 },
    { title: "Ответ по графу", start: 4, end: 5 },
    { title: "Wikontic для контролируемой генерации обучающих данных", start: 6, end: 8 },
  ];
  const steps = [
    { chapter: 0, title: "Как извлекаются факты для графа знаний", description: "" },
    { chapter: 0, title: "Согласуем граф с онтологией", description: "" },
    { chapter: 0, title: "Объединяем названия одной сущности", description: "" },
    { chapter: 0, title: "Получаем связный граф фактов", description: "" },
    { chapter: 1, title: "В выдаче ретрива в RAG не хватает связующего фрагмента", description: "В найденных фрагментах нет связи между системой и сетями." },
    { chapter: 1, title: "KG-RAG: находим ответ по связям графа", description: "Связующее ребро найдено среди фактов всего корпуса." },
    { chapter: 2, title: "Выбираем структуру вопроса", description: "Wikontic, извлекая граф из текста, позволяет управлять сложностью вопроса, используемым контекстом и валидировать ответ в графе с итогом рассуждения sLLM." },
    { chapter: 2, title: "Получаем примеры для обучения", description: "Выберите вопрос: его основание и ответ выделены в графе." },
    { chapter: 2, title: "Датасет OCC-RAG и результаты обучения", description: "" },
  ];
  const facts = [
    { id: "project", subject: "проект", relation: "содержит", object: "жилой комплекс", nodes: ["project", "complex"], edge: "project-complex", source: 0 },
    { id: "year", subject: "требования", relation: "утверждены в", object: "2024", qualifier: "контекст: проект", nodes: ["requirements", "year"], edge: "requirements-year", source: 0 },
    { id: "requirements", subject: "требования", relation: "для объекта", object: "жилой комплекс", nodes: ["requirements", "complex"], edge: "requirements-complex", source: 0 },
    { id: "buildings", subject: "жилой комплекс", relation: "включает", object: "три корпуса", nodes: ["complex", "buildings"], edge: "complex-buildings", source: 0 },
    { id: "parking", subject: "ЖК", relation: "содержит", canonicalRelation: "включает", object: "подземный паркинг", nodes: ["complex", "parking"], edge: "complex-parking", source: 0 },
    { id: "monitoring", subject: "объект", relation: "имеет в составе", canonicalRelation: "включает", object: "система мониторинга", nodes: ["complex", "monitoring"], edge: "complex-monitoring", source: 0 },
    { id: "networks", raw: { subject: "инженерные сети", relation: "контролируются", object: "система мониторинга", reverse: true }, subject: "система мониторинга", relation: "контролирует", object: "инженерные сети", nodes: ["monitoring", "networks"], edge: "monitoring-networks", source: 1 },
    { id: "risks", subject: "сети", relation: "связаны с", object: "эксплуатационные риски", nodes: ["networks", "risks"], edge: "networks-risks", source: 1 },
  ];
  const documents = [
    { title: "Проектные требования", paragraphs: [
      [{ text: "Материалы подготовлены к совещанию. " }, { text: "Проект содержит жилой комплекс", facts: ["project"] }, { text: ". " }, { text: "Требования к жилому комплексу утверждены в 2024 году", facts: ["year", "requirements"] }, { text: ". " }, { text: "Жилой комплекс включает три корпуса", facts: ["buildings"] }, { text: ". " }, { text: "ЖК содержит подземный паркинг", facts: ["parking"] }, { text: ". " }, { text: "Объект имеет в составе систему мониторинга", facts: ["monitoring"] }, { text: "." }],
    ] },
    { title: "Отчёт об эксплуатации", paragraphs: [
      [{ text: "Инженерные сети контролируются системой мониторинга", facts: ["networks"] }, { text: ". " }, { text: "Сети связаны с эксплуатационными рисками", facts: ["risks"] }, { text: "." }],
    ] },
  ];
  // Keep all mentions and all eight facts throughout the animation, as in
  // the original graphBefore / graphAfter example. Only aliases disappear.
  const rawNodes = [
    { id: "project", rawType: "проектная документация", canonical: "project", label: "проект", x: 130, y: 80 },
    { id: "requirements", rawType: "проектные требования", canonical: "requirements", label: "требования", x: 440, y: 80 },
    { id: "year", rawType: "год", canonical: "year", label: "2024", x: 750, y: 80 },
    { id: "complex", rawType: "жилой объект", canonical: "complex", label: "жилой комплекс", x: 130, y: 240 },
    { id: "buildings", rawType: "корпуса", canonical: "buildings", label: "три корпуса", x: 440, y: 240 },
    { id: "jk", rawType: "жилой комплекс", canonical: "complex", label: "ЖК", x: 130, y: 400 },
    { id: "parking", rawType: "паркинг", canonical: "parking", label: "подземный паркинг", x: 440, y: 400 },
    { id: "object", rawType: "объект недвижимости", canonical: "complex", label: "объект", x: 130, y: 560 },
    { id: "monitoring", rawType: "мониторинговая система", canonical: "monitoring", label: "система мониторинга", x: 440, y: 560 },
    { id: "networks", rawType: "коммунальные сети", canonical: "networks", label: "инженерные сети", x: 750, y: 560 },
    { id: "nets", rawType: "сети", canonical: "networks", label: "сети", x: 750, y: 240 },
    { id: "risks", rawType: "риски эксплуатации", canonical: "risks", label: "эксплуатационные риски", x: 750, y: 400 },
  ];
  const rawEdges = [
    { fact: "project", source: "project", target: "complex" },
    { fact: "year", source: "requirements", target: "year" },
    { fact: "requirements", source: "requirements", target: "complex" },
    { fact: "buildings", source: "complex", target: "buildings" },
    { fact: "parking", source: "jk", target: "parking" },
    { fact: "monitoring", source: "object", target: "monitoring" },
    { fact: "networks", source: "networks", target: "monitoring" },
    { fact: "risks", source: "nets", target: "risks" },
  ];
  // Compact document fragments share SVG coordinates with the graph, so
  // a phrase can literally travel to its nodes and relationship.
  const fragments = [
    { facts: ["project"], y: 110, lines: ["Проект содержит", "жилой комплекс."] },
    { facts: ["year", "requirements"], y: 180, lines: ["Требования к жилому комплексу", "утверждены в 2024 году."] },
    { facts: ["buildings"], y: 250, lines: ["Жилой комплекс включает", "три корпуса."] },
    { facts: ["parking"], y: 320, lines: ["ЖК содержит", "подземный паркинг."] },
    { facts: ["monitoring"], y: 390, lines: ["Объект имеет в составе", "систему мониторинга."] },
    { facts: ["networks"], y: 510, lines: ["Инженерные сети контролируются", "системой мониторинга."] },
    { facts: ["risks"], y: 580, lines: ["Сети связаны", "с эксплуатационными рисками."] },
  ];
  const nodes = [
    { id: "project", label: "проект", type: "документ", x: 110, y: 240, aliases: ["проект"] },
    { id: "complex", label: "жилой комплекс", type: "строительный объект", x: 340, y: 240, aliases: ["ЖК", "жилой комплекс", "объект"] },
    { id: "buildings", label: "три корпуса", type: "здание", x: 580, y: 80, aliases: ["три корпуса"] },
    { id: "parking", label: "подземный паркинг", type: "инфраструктура", x: 340, y: 410, aliases: ["подземный паркинг"] },
    { id: "monitoring", label: "система мониторинга", type: "инженерная система", x: 580, y: 240, aliases: ["система мониторинга"] },
    { id: "networks", label: "инженерные сети", type: "инженерная система", x: 820, y: 240, aliases: ["сети", "инженерные сети"] },
    { id: "requirements", label: "требования", type: "требование", x: 340, y: 80, aliases: ["требования"] },
    { id: "year", label: "2024", type: "дата", x: 110, y: 80, aliases: ["2024"] },
    { id: "risks", label: "эксплуатационные риски", type: "риск", x: 820, y: 410, aliases: ["эксплуатационные риски"] },
  ];
  const edges = facts.map((fact) => ({ id: fact.edge, source: fact.nodes[0], target: fact.nodes[1], label: fact.canonicalRelation || fact.relation, qualifier: fact.qualifier, fact: fact.id }));
  const answerPath = ["complex-monitoring", "monitoring-networks", "networks-risks"];
  const paths = [
    { nodes: ["monitoring", "networks"], edges: ["monitoring-networks"], question: "Что контролирует система мониторинга?", answer: "Инженерные сети." },
    { nodes: ["complex", "monitoring", "networks"], edges: ["complex-monitoring", "monitoring-networks"], question: "Что контролирует система мониторинга, входящая в состав жилого комплекса?", answer: "Инженерные сети." },
    { nodes: ["project", "complex", "monitoring", "networks"], edges: ["project-complex", "complex-monitoring", "monitoring-networks"], question: "Что контролирует система мониторинга жилого комплекса, описанного в проекте?", answer: "Инженерные сети." },
  ];
  function pathText(edgeIds) {
    if (!edgeIds.length) return "";
    const selected = edgeIds.map((id) => edges.find((edge) => edge.id === id));
    return nodes.find((node) => node.id === selected[0].source).label + selected.map((edge) =>
      ` — ${edge.label} — ${nodes.find((node) => node.id === edge.target).label}`).join("");
  }
  const structuredExamples = [
    { kind: "set", label: "Агрегация", question: "Какие объекты включает жилой комплекс по проектным требованиям? Перечислите все.", answer: "Три корпуса, подземный паркинг и система мониторинга.", answers: ["buildings", "parking", "monitoring"], edges: ["complex-buildings", "complex-parking", "complex-monitoring"], explanation: "Нужны все три объекта отношения «включает» в данном фрагменте графа. Один или два — неполный ответ." },
    { kind: "conditional", label: "Вопрос со сложным условием", question: "Какая система входит в жилой комплекс и при этом контролирует инженерные сети?", answer: "Система мониторинга.", answers: ["monitoring"], edges: ["complex-monitoring", "monitoring-networks"], explanation: "Ответ — общая вершина двух условий, а не путь: входит в комплекс и контролирует сети." },
  ];
  function evidence(edgeIds) {
    return edgeIds.map((id) => {
      const edge = edges.find((item) => item.id === id), fact = facts.find((item) => item.id === edge.fact);
      return { subject: nodes.find((node) => node.id === edge.source).label, relation: edge.label,
        object: nodes.find((node) => node.id === edge.target).label, qualifier: edge.qualifier || null, source: documents[fact.source].title };
    });
  }
  function dataset() {
    return [...paths.map((path) => ({ kind: "path", question: path.question, answer: path.answer, hops: path.edges.length,
      answers: ["инженерные сети"], path: evidence(path.edges), demonstration: true })),
      ...structuredExamples.map((item) => ({ kind: item.kind, question: item.question, answer: item.answer,
        answers: item.answers.map((id) => nodes.find((node) => node.id === id).label), evidence: evidence(item.edges),
        completenessScope: item.kind === "set" ? "Все объекты отношения «включает» для жилого комплекса в учебном графе" : undefined,
        demonstration: true }))];
  }
  window.WalkthroughData = { chapters, steps, facts, documents, rawNodes, rawEdges, fragments, nodes, edges, answerPath, paths, pathText, structuredExamples, dataset };
})();

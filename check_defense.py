"""9.3. Дополнительная проверка результатов MTS_Triage_Routing.

Сохраните файл рядом с ноутбуком. В активном ядре после раздела 9.2
выполните  %run -i check_defense.py
Скрипт читает переменные ноутбука и файл оценок, если он есть.
Он не меняет прогнозы, файлы проекта или настройки обучения.
В отчёт не попадают тексты клиентов и идентификаторы диалогов.
"""


def mts_defense_check(ns):
    import re
    from collections import Counter
    from pathlib import Path
    import pandas as pd

    required = ("gen_metrics", "classify_report", "probe_frame", "test_small", "ctrl_search",
                "BEST_RETRIEVER", "KB_CONTROL", "control_cases", "audit_frame", "review_file",
                "review_stats", "manual", "latency", "MODE", "DEVICE", "INTENTS", "train",
                "CLIENT_HEAD_TURNS", "HIGH", "LOW", "FORCE_REBUILD", "REASON")
    missing = [k for k in required if k not in ns]
    if missing:
        raise RuntimeError("Нужно активное ядро после раздела 9.2 и команда %run -i check_defense.py. "
                           "Не найдены переменные " + ", ".join(missing))

    def share(k, n):
        return f"{k}/{n} ({k/n:.1%})" if n else "нет данных"

    def heading(text):
        print("\n" + text)

    g, cls = ns["gen_metrics"], ns["classify_report"]
    print(f"9.3. Сверка для защиты · {ns['MODE']} · {ns['DEVICE']} · FORCE_REBUILD={ns['FORCE_REBUILD']}")
    if ns["FORCE_REBUILD"]:
        print("Чтение кэша выключено. Для возобновления с совместимой контрольной точки нужен False.")
    head = ns["latency"]
    print(f"После прогрева · {head['n']} запросов · p50 {head['p50_ms']:.1f} мс · p95 {head['p95_ms']:.1f} мс")

    heading("1. Классификация на двух видах разметки")
    print(f"Автоматическая разметка · {cls['silver_n']} диалогов · макро-F1")
    print(pd.DataFrame({m: {k: v["macro_f1"] for k, v in vals.items()}
                        for m, vals in cls["silver"].items()}).round(4).to_string())
    gold = ns.get("gold_view")
    if cls.get("gold_n") and gold is not None and "selected" in gold:
        if len(gold) != cls["gold_n"] or not gold.conversation_id.is_unique:
            raise ValueError("Состав ручного теста расходится с отчётом.")
        print(f"Ручная разметка темы · {len(gold)} диалогов")
        for model, result in cls["gold"].items():
            print(f"  {model} · макро-F1 {result['macro_f1']:.4f} · верно {result['correct']}/{len(gold)}")
        if "transformer" in cls["gold"] and callable(ns.get("paired_interval")):
            lo, hi = ns["paired_interval"](gold.gold_intent, gold.baseline, gold.selected, ns["INTENTS"])
            delta = cls["gold"]["selected"]["macro_f1"] - cls["gold"]["baseline"]["macro_f1"]
            print(f"Ансамбль минус базовая модель · {delta:+.4f} · парный бутстрэп, 95% [{lo:+.4f}, {hi:+.4f}]")
            if lo <= 0 <= hi:
                print("Интервал включает ноль. Преимущество на этом тесте не установлено.")
        errors = gold.loc[gold.gold_intent.ne(gold.selected)]
        print(f"Ошибки итоговой модели · {len(errors)}. Самые частые пары «эталон → прогноз»")
        for (a, b), count in errors.groupby(["gold_intent", "selected"]).size().nlargest(5).items():
            print(f"  {a} → {b} · {count}")

    heading("2. Маршрут и срочность")
    pieces = [g["routing_comparison"]]
    if "routing_remaining" in g:
        pieces.append(g["routing_remaining"])
    n, old, new, fixed, lost = [sum(v[key] for v in pieces)
                                for key in ("n", "before", "after", "fixed", "lost")]
    if new - old != fixed - lost or n != len(ns["test_small"]):
        raise ValueError("В разделе 6.7 проверьте охват теста и баланс изменений маршрута.")
    print(f"Совпадение с автоматической меткой · {old}/{n} ({old/n:.2%}) → {new}/{n} ({new/n:.2%})")
    print(f"Исправлено {fixed} · новых ошибок {lost} · изменение {new-old:+d} ({100*(new-old)/n:+.3f} п. п.)")
    probes = ns["probe_frame"]
    high = probes.urgency.eq("high")
    pred = probes.pred_urgency.eq("high")
    right = int((high & pred).sum())
    print(f"Авторские сценарии · верный отдел {share(int(probes.route.eq(probes.expected_route).sum()), len(probes))}")
    print(f"P1 · полнота {share(right, int(high.sum()))} · точность {share(right, int(pred.sum()))}")
    for i, row in enumerate(probes.itertuples(), 1):
        if row.urgency != row.pred_urgency or row.route != row.expected_route:
            print(f"  Сценарий {i} · ожидали {row.urgency}, {row.expected_route} · получили {row.pred_urgency}, {row.route}")
    print("Сценарии проверяют отдельные ситуации. Их доли нельзя переносить на весь корпус.")

    heading("3. Поиск и решение о выдаче ответа")
    rows, control = ns["control_cases"], ns["KB_CONTROL"]
    rr, refusals = [], Counter()
    issued = matched = 0
    for result, (query, expected) in zip(rows, control, strict=True):
        if result["message"] != query or not expected:
            raise ValueError("Проверьте соответствие контрольных запросов и ответов.")
        ids = {doc[0] for doc in result["retrieved"][:3] if doc[2] != 0}
        rr.append(len(set(expected) & ids) / len(expected))
        if result["abstained"]:
            refusals[result["reason"]] += 1
        else:
            issued += 1
            matched += int(bool(set(result["citations"]) & set(expected)))
    full_r = ns["ctrl_search"][ns["BEST_RETRIEVER"]]["recall@3"]
    print(f"Контроль по ID статей · {len(rows)} запросов · Recall@3 по всей базе {full_r:.4f}")
    print(f"Recall@3 в выдаче помощника с учётом темы и повторного поиска · {sum(rr)/len(rr):.4f}")
    print(f"Выдано {share(issued, len(rows))} · верная статья среди выданных {share(matched, issued)}")
    print(f"Доля всех запросов с ответом по нужной статье · {share(matched, len(rows))}")
    for reason, cnt in refusals.most_common():
        print(f"  Отказ · {ns['REASON'].get(reason, reason)} · {cnt}")
    print(f"Посторонние запросы · отказ {share(g['ood']['abstained'], g['ood']['n'])}")
    print(f"Корпус · {g['n']} диалогов · черновик {g['answered']} · "
          f"профильный отдел без черновика {g['routed_without_draft']} · "
          f"первая линия {g['routing_comparison']['first_line']}")
    print("Совпадение текста со статьёй само по себе не доказывает полезность совета.")

    heading("4. Оценки из CSV")
    path = Path(ns["review_file"])
    if path.is_file():
        ratings = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        check = ns["review_stats"](ratings)
        if check != ns["manual"]:
            raise ValueError("Файл оценок и итоги раздела 8.2 расходятся. Выполните 8.2, 9.1 и 9.2 повторно.")
        sample = ns["audit_frame"][["review_id", "abstained"]].merge(
            ratings[["review_id", "correct"]], on="review_id", how="left", validate="one_to_one")
        sample = sample.loc[sample.correct.isin(["0", "1"])]
        print(f"Оценено {len(sample)} из {check['assigned']} · верно {share(int(sample.correct.eq('1').sum()), len(sample))}")
        for flag, title in [(False, "Уместные черновики"), (True, "Обоснованные отказы")]:
            group = sample.loc[sample.abstained.eq(flag)]
            print(f"  {title} · {share(int(group.correct.eq('1').sum()), len(group))}")
        if "comment" in ratings and ratings.comment.str.contains("Предварительная оценка ИИ", regex=False).any():
            print("В комментариях есть предварительные оценки ИИ. Сверьте их с решениями рецензента.")
        print("Укажите в отчёте, кто и как проверял решения. Авторство невозможно подтвердить по цифрам.")
    else:
        print("Файл с оценками отсутствует. Разбивка на черновики и отказы недоступна.")

    heading("5. Диагностика правил и длины контекста")
    # Считаем чувствительность меток к границам слова. Сами метки не меняем.
    for title, part in [("Обучение базовой модели", ns["train"]), ("Общий тест", ns["test_small"])]:
        n_changed = 0
        for txt, mood, urgency in zip(part.client_head, part.sentiment, part.urgency, strict=True):
            if mood != "negative" or urgency != "high":
                continue
            t = txt.lower()
            if ("need" in t and "now" in t and not re.search(r"\bnow\b", t)
                    and "today" not in t and not any(w in t for w in ns["HIGH"])):
                n_changed += 1
        print(f"{title} · {n_changed}/{len(part)} меток high зависят от совпадения now внутри другого слова.")
    print("Это чувствительность автоматической разметки. Проверка правильности каждой метки требует человека.")
    if callable(ns.get("tokenizer")) and ns.get("TF_OK"):
        tok = ns["tokenizer"]
        texts = ns["test_small"].client_head.tolist()
        lengths = []
        for i in range(0, len(texts), 256):
            lengths.extend(tok(texts[i:i+256], truncation=False, return_length=True,
                               return_attention_mask=False, verbose=False)["length"])
        for task, key in [("NER", "NER_MAX_LEN"), ("Классификация", "MAX_LEN")]:
            lim = ns[key]
            print(f"{task} · контекст длиннее {lim} токенов у {share(sum(int(k)>lim for k in lengths), len(lengths))}")
        print("Здесь проверяется объединённый контекст диалога. В разделе 4.3 NER оценивается на отдельных репликах.")


if __name__ == "__main__":
    mts_defense_check(globals())

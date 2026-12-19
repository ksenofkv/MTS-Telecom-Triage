"""Сверка результатов после раздела 9.4 ноутбука V5. Нужен Python 3.10+.

Скрипт работает локально, не загружает модели и не читает файлы с исходными
ручными оценками. Отсутствие оценок допускается. Сверяются выгрузки раздела 8.2.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

INTRO = "Thanks for contacting support. "
NO_ADVICE = ("I need more information to confirm the right procedure. "
             "A support specialist should review this request.")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def review_id(row):
    # Идентификатор содержит текст, статью и ответ. Одного номера диалога недостаточно.
    digest = hashlib.sha256()
    for part in ("triage-v3", row["conversation_id"], row["query"], row["agent_draft"], row["rag_doc"]):
        data = json.dumps(part, ensure_ascii=False).encode()
        digest.update(len(data).to_bytes(8, "big") + data)
    return digest.hexdigest()[:20]


def verify(folder):
    folder = Path(folder)

    def require(files, hint):
        missing = [name for name in files if not (folder / name).is_file() or not (folder / name).stat().st_size]
        if missing:
            raise ValueError(f"{hint} Отсутствуют или пусты файлы {', '.join(missing)}.")

    def compare_board(name, metrics, columns):
        table = index(rows(name), "variant")
        check(table.keys() == metrics.keys(), f"Состав моделей в {name}")
        for method, counts in metrics.items():
            for col in columns:
                check(math.isclose(float(table[method][col]), counts[col], abs_tol=1e-12),
                      f"Расхождение в {name} · {method} · {col}")

    check(folder.is_dir(), f"Не найден каталог {folder}. Укажите папку запуска с metrics.json.")
    require(["config.json", "metrics.json", "environment.json"], "Сначала выполните разделы 0–9.1.")

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8-sig"))

    def rows(name):
        with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            check(fields and len(fields) == len(set(fields)), f"{name} пуст или содержит повторяющиеся столбцы")
            table = list(reader)
            check(all(None not in row and None not in row.values() for row in table), f"Повреждены строки {name}")
            return table

    def index(table, field="conversation_id"):
        result = {r[field]: r for r in table}
        check(len(result) == len(table) and "" not in result, f"Пропущен или повторяется {field}")
        return result

    cfg, m, env = map(read, ["config.json", "metrics.json", "environment.json"])
    mode, gen = m["mode"], m["generation"]
    check("audit" in m, "Запуск не завершен. Выполните 9.3 и 9.4 в том же ядре.")
    require(["routing_ab.csv", "gold_errors.csv"], "Завершите разделы 9.3 и 9.4.")
    require(["run_summary.csv", "audit_summary.md"], "Для итоговой выгрузки выполните 9.4.")
    check(cfg["route_policy"] == "service-kb-v5", "Нужны правила V5")
    check(mode == cfg["mode"] and cfg["device"] == env["device"], "Расхождение сред")
    check(mode in {"full", "lite", "baseline"}, "Неизвестный режим запуска")
    required_checks = {"transformer", "neural_ner", "all_retrievers", "full_profile", "gold_complete"}
    if cfg["deberta"]["enabled"]:
        required_checks.add("deberta")
    if cfg["reranker"]["enabled"]:
        required_checks.add("cross_encoder")
    check(required_checks <= m["checks"].keys(), "Нет результатов обязательных проверок в metrics.json")
    if mode == "full":
        failed = [k for k, passed in m["checks"].items() if not passed]
        check(not failed, f"Неполный запуск full. Проверьте {', '.join(failed)}.")
    # Повторяем перечень обязательных файлов из раздела 9.1. Дополнительные CSV оценок не обязательны.
    files = """
    metrics.json knowledge_base.json config.json environment.json classification_silver.csv
    agent_assistant_results.csv conversations_labeled.csv draft_control.csv ood_control.csv
    review_template.csv review_to_complete.csv retrieval_control.csv ensemble_validation.csv
    threshold_validation.csv leaderboard_classification.csv leaderboard_task_ranks.csv
    leaderboard_gold.csv leaderboard_ner.csv leaderboard_search_val.csv leaderboard_search_test.csv
    leaderboard_search_articles.csv pipeline_comparison.csv pipeline_cases.csv v5_changes.csv
    review_summary.csv review_sources.csv review_v4.csv review_pending.csv threshold_cases.csv
    holdout_cases.csv confirm_cases.csv policy_ab.csv new_scenarios.csv audit_fresh.csv
    subintent_cases.csv subintent_scores.csv selected_weights.csv reranker_comparison.csv
    gold_predictions.csv scenario_predictions.csv eda_overview.png intent_balance.png
    baseline_results.png transformer_results.png retrieval_results.png draft_audit.png
    presentation_examples/examples.csv presentation_examples/dialogues.csv
    """.split()
    if m["checks"]["transformer"]:
        files.extend(["multitask_distilbert.pt", "multitask_labels.json", "encoder_config/config.json",
                      "tokenizer/tokenizer.json", "ner_distilbert/config.json", "ner_distilbert/tokenizer.json",
                      "ner_distilbert/model.safetensors"])
    if cfg["deberta"]["enabled"]:
        files.extend(["multitask_deberta.pt", "deberta_tokenizer/tokenizer.json", "deberta_config/config.json"])
        check(cfg["deberta"]["precision"] == "fp32", "Для финальной версии V5 нужна DeBERTa в FP32")
    require(files, "Выгрузка раздела 9.1 неполная.")

    # Метрики общего теста, контроль NER и три выборки поиска.
    cls, retrieval = m["classification"], m["retrieval"]
    silver = {k: {t: v["macro_f1"] for t, v in scores.items()} for k, scores in cls["silver"].items()}
    compare_board("leaderboard_classification.csv", silver, cls["labels"])
    compare_board("leaderboard_gold.csv", cls["gold"], ("macro_f1", "accuracy", "correct"))
    compare_board("leaderboard_ner.csv", m["ner"]["controls"], ("tp", "fp", "fn", "micro_f1", "micro_recall", "micro_precision"))
    for sample in [*m["ner"]["controls"].values(), m["ner"]["test_silver"], m["ner"]["validation"]]:
        if sample:
            tp, fp, fn = (sample[k] for k in ("tp", "fp", "fn"))
            check(math.isclose(sample["micro_f1"], 2 * tp / max(1, 2 * tp + fp + fn)), "Микро-F1 NER")
    method = retrieval["selected"]
    check(method == cfg["selected_search"], "Итоговый метод поиска")
    for suffix, split in (("val", "val"), ("test", "test"), ("articles", "control")):
        check(method in retrieval[split], f"Нет выбранного метода поиска · {split}")
        compare_board(f"leaderboard_search_{suffix}.csv", retrieval[split],
                      ("mrr", "hit@1", "recall@1", "recall@3", "recall@5", "hit@5"))
    check(cls["silver_n"] == retrieval["sizes"]["test"] == gen["routing_total"]["n"], "Число тестовых диалогов")

    gold = index(rows("gold_predictions.csv"))
    check(len(gold) == m["classification"]["gold_n"], "Размер ручного теста")
    check(sum(r["selected"] != r["gold_intent"] for r in gold.values()) == m["audit"]["gold_errors"],
          "Число ошибок на ручном тесте")
    check(rows("gold_errors.csv") == [r for r in gold.values() if r["selected"] != r["gold_intent"]],
          "В gold_errors.csv должны быть ошибки выбранной модели")
    labels = cls["labels"]["intent"]
    for variant, stats in cls["gold"].items():
        pairs = [(r["gold_intent"], r[variant]) for r in gold.values()]
        support = Counter(k for pair in pairs for k in pair)
        hits = Counter(y for y, p in pairs if y == p)
        f1 = sum(2 * hits[k] / max(1, support[k]) for k in labels) / len(labels)
        check(sum(hits.values()) == stats["correct"] and math.isclose(f1, stats["macro_f1"])
              and math.isclose(sum(hits.values()) / len(gold), stats["accuracy"]), f"Ручной тест · {variant}")

    weights = index(rows("selected_weights.csv"), "task")
    check(set(weights) == set(cfg["weights"]) == {"intent", "sub_intent", "sentiment", "urgency"},
          "Пропущены задачи классификации")
    for key, row in weights.items():
        w = {k: float(v) for k, v in row.items() if k != "task"}
        check(min(w.values()) >= 0 and math.isclose(sum(w.values()), 1)
              and all(math.isclose(w.get(k, 0), cfg["weights"][key].get(k, 0)) for k in w.keys() | cfg["weights"][key].keys()),
              f"Веса ансамбля для {key}")

    ab = gen["policy_ab"]
    compare = rows("policy_ab.csv")
    check(compare and "v5" in compare[0], "Нужно сравнение V4 и V5")
    for row, stat in zip(compare, ab["counts"], strict=True):
        check(row == {k: str(v) for k, v in stat.items()}, "Не совпали policy_ab.csv и metrics.json")
        check(int(row["v5"]) - int(row["v4"]) == int(row["Изменение"]), "Разница V4 и V5")
    fields = ("n", "before", "after", "fixed", "lost")
    for row, stat in zip(rows("routing_ab.csv"), (gen["routing_total"], m["audit"]["model_comparison"]), strict=True):
        n, old, new, fixed, lost = (int(row[k]) for k in fields)
        check((n, old, new, fixed, lost) == tuple(stat[k] for k in fields)
              and new - old == fixed - lost and math.isclose(float(row["delta_pp"]), 100 * (new - old) / n),
              "Баланс изменений маршрута")

    kb = index(read("knowledge_base.json"), "id")
    check(len(kb) == 32, "Состав базы знаний")
    cases = index(rows("agent_assistant_results.csv"))
    check(len(cases) == gen["n"], "Число обращений")
    check(Counter(r["reason"] for r in cases.values()) == gen["decisions"], "Причины отказов")
    check(Counter(r["dialog_outcome"] for r in cases.values()) == m["outcomes"], "Исходы диалогов")
    changes = index(rows("v5_changes.csv"))
    changed, routes = set(), Counter()
    given = new = lost = 0
    for i, (cid, row) in enumerate(cases.items(), 2):
        doc, meta = row["rag_doc"], json.loads(row["prompt"])
        draft = doc != "ABSTAINED"
        previous, source = row["previous_doc"], row["source_field"]
        target = cfg["routes"][row["silver_intent"]]
        old_ok, new_ok = row["previous_route"] == target, row["route"] == target
        routes.update(before=int(old_ok), after=int(new_ok), fixed=int(new_ok and not old_ok),
                      lost=int(old_ok and not new_ok), first_line=int(row["route"] == cfg["review_route"]), n=1)
        check(not previous or previous in kb, f"Статья V4 в строке {i}")
        new += draft and not previous
        lost += not draft and bool(previous)
        before = (row["previous_route"], previous or "ABSTAINED", row["previous_reason"])
        if before != (row["route"], doc, row["reason"]) or source == "client_followup":
            changed.add(cid)
            check(cid in changes and all(changes[cid][k] == row[k] for k in ("previous_doc", "rag_doc", "route", "reason"))
                  and changes[cid]["new_draft"] == str(draft and not previous), f"Изменение в строке {i}")
        check(row["abstained"] == str(not draft) and row["priority"] in {"P1", "P2", "P3"}
              and meta["template"] == "kb_client_v1", f"Статус, приоритет или шаблон в строке {i}")
        if draft:
            given += 1
            rank = float(row["source_rank"])
            rag = json.loads(row["rag"])
            check(doc in kb and kb[doc]["route"] == row["route"] and rank.is_integer()
                  and 1 <= rank <= len(rag) <= cfg["top_k"] and rag[int(rank)-1][0] == doc, f"Статья в строке {i}")
            check(source == "client_text" or (doc == "KB-NET-01" and source == "client_followup"),
                  f"Недопустимое поле статьи в строке {i}")
            check(meta["selected_id"] == doc and row["reason"] == "ok" and meta["prefix"] == INTRO.rstrip()
                  and meta["source_field"] == source and meta["refusal"] is None and float(row["groundedness"]) == 1
                  and row["agent_draft"] == INTRO + kb[doc][source], f"Текст или источник в строке {i}")
        else:
            check(meta["selected_id"] is None and meta["refusal"] == row["reason"]
                  and row["reason"] != "ok" and not row["groundedness"], f"Отказ в строке {i}")
            check(row["agent_draft"] == NO_ADVICE, f"Текст отказа в строке {i}")
    check(routes == gen["routing_comparison"], "Маршруты выборки проверки черновиков")
    check(changed == changes.keys() and len(changes) == ab["changed"], "Состав v5_changes.csv")
    check((given, len(cases) - given) == (gen["answered"], gen["abstained"]), "Число ответов")
    check((new, lost) == (ab["new_drafts"], ab["new_refusals"]), "Изменения числа ответов")

    ctrl = rows("draft_control.csv")
    right = sum(r["chosen"] in r["expected"].split(",") for r in ctrl)
    refs = sum(bool(r["chosen"]) for r in ctrl)
    counts = gen["article_control"]
    check((len(ctrl), refs, right) == (counts["n"], counts["answers"], counts["correct_sources"]), "Контрольные статьи")
    outside = rows("ood_control.csv")
    refused = sum(r["abstained"] == "True" for r in outside)
    check((len(outside), refused) == (gen["ood"]["n"], gen["ood"]["abstained"]), "Отказы вне тематики")

    recovered = [r for r in ctrl if r["chosen"] and not r["previous_doc"]]
    check(gen["recovered_control"] == dict(given=len(recovered), correct=sum(
        r["chosen"] in r["expected"].split(",") for r in recovered)), "Замененные отказы на контроле")

    seen = {r["query"] for r in ctrl + outside}
    for key, name, size in (("new_scenarios", "new_scenarios.csv", 42), ("holdout", "holdout_cases.csv", 45),
                            ("confirm", "confirm_cases.csv", 50), ("fresh_v5", "audit_fresh.csv", 60)):
        table = rows(name)
        check(len(table) == size * 2, f"Число строк в {name}")
        inputs = {}
        for v in ("v4", "v5"):
            group = index([r for r in table if r["version"] == v], "query")
            what = f"{name}, {v}"
            labels = {q: (r["expected"], r["expected_docs"]) for q, r in group.items()}
            check(len(group) == size and (not inputs or inputs == labels), f"Различаются запросы или эталоны {what}")
            inputs = labels
            nd = match = pos = hits = misses = abstain = out = 0
            for r in group.values():
                doc = r["article"]
                domain = r["expected"] != cfg["review_route"]
                expected = set(r["expected_docs"].split(",")) - {""}
                check(expected <= kb.keys() and (not doc or doc in kb), f"Неизвестный ID статьи {what}")
                if key != "new_scenarios":
                    check((r["eligible"], r["must_refuse"]) == (str(bool(expected)), str(not expected)),
                          f"Признак обязательного отказа {what}")
                check(r.get("correct", r.get("valid")) == str(doc in expected), f"Оценка статьи {what}")
                nd += domain
                match += domain and r["expected"] == r["route"]
                out += not domain and r["expected"] == r["route"]
                pos += bool(expected)
                hits += doc in expected
                misses += bool(expected) and not doc
                abstain += not expected and not doc
            if key == "new_scenarios":
                stats = {"Запросов по связи": nd, "Отдел верен": match, "Со статьей в эталоне": pos,
                         "Верных ссылок": hits, "Ошибочных ссылок": pos-hits-misses, "Посторонних": size-nd,
                         "На первой линии": out, "Отказов вне тематики": abstain}
            else:
                stats = {"Профильных": nd, "Верный отдел": match, "Есть инструкция": pos, "Верная статья": hits,
                         "Ошибочная статья": pos-hits-misses, "Пропущенные ответы": misses, "Нужен отказ": size-pos,
                         "Верные отказы": abstain, "Верное решение": hits+abstain, "Всего": size}
            check(stats.items() <= gen[key][v].items(), f"Метрики серии {what}")
        check(seen.isdisjoint(inputs), f"Запросы {name} совпадают с другими проверками")
        seen.update(inputs)
        if key == "fresh_v5":
            fresh = inputs

    # Из CSV восстанавливаем зафиксированные до теста запросы и эталоны.
    topics = {name: key for key, name in cfg["routes"].items()}
    targets = [dict(q=q, topic=topics.get(dept), ids=docs.split(",") if docs else [], must_refuse=not docs)
               for q, (dept, docs) in fresh.items()]
    digest = hashlib.sha256(json.dumps(targets, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
    expected_hash = "d341dcaed839f146f68b10dd1c83001d5956db4d62442436b044eb79065fde53"
    check(digest.hexdigest() == gen["fresh_sha256"] == expected_hash, "Изменился состав или порядок новой серии")

    # Независимый расчет F1 по однозначным обращениям из новой серии.
    sub = gen["subintent"]
    examples = index(rows("subintent_cases.csv"), "query")
    scores = index(rows("subintent_scores.csv"), "model")
    truth = {q: ids for q, (_, ids) in fresh.items() if ids and "," not in ids}
    labels = sorted(set(truth.values()))
    check({q: r["expected"] for q, r in examples.items()} == truth and len(truth) == sub["n"]
          and labels == sub["labels"] and len(labels) == sub["n_labels"], "Выборка подтипов")
    check(scores.keys() == sub["methods"].keys() and sub["default"] in scores, "Модели подтипов")
    for model, report in scores.items():
        stats = {}
        for suffix, score in (("", "macro_f1"), (" (oracle)", "oracle_macro_f1")):
            pairs = [(truth[q], r[model+suffix]) for q, r in examples.items()]
            support = Counter(k for pair in pairs for k in pair)
            hits = Counter(t for t, p in pairs if t == p)
            stats[score] = sum(2 * hits[k] / support[k] for k in labels) / len(labels)
            if not suffix:
                stats["accuracy"] = sum(hits.values()) / len(pairs)
        check(all(math.isclose(float(report[k]), x) and math.isclose(sub["methods"][model][k], x)
                  for k, x in stats.items()), f"Метрики подтипов {model}")

    # Сверяем обе оценки с фактическим решением каждой версии. Оценка V4 не заменяет изменившееся решение V5.
    review = rows("review_to_complete.csv")
    v4 = rows("review_v4.csv")
    check(index(review).keys() == index(v4).keys(), "Для ручной проверки взяты разные диалоги")
    check([r for r in review if not r["correct"]] == rows("review_pending.csv"), "Состав review_pending.csv")
    sources = rows("review_sources.csv")
    review_summary = index(rows("review_summary.csv"), "Версия")
    for version, table, manual in (("V4", v4, m["manual_v4"]), ("V5", review, m["manual"])):
        summary = review_summary[version]
        check(tuple(int(summary[k]) for k in ("Всего", "Проверено", "Верно", "Без оценки")) ==
              (len(table), manual["reviewed"], manual["correct"], len(table)-manual["reviewed"]),
              f"Итоги ручной проверки {version}")
        check(len(index(table, "review_id")) == min(30, len(cases)), f"Размер ручной проверки {version}")
        check(sum(int(r["Зачтено " + version]) for r in sources) == manual["reviewed"], f"Источники оценок {version}")
        for r in table:
            case = cases[r["conversation_id"]]
            doc = (case["previous_doc"] or "ABSTAINED") if version == "V4" else case["rag_doc"]
            source = "client_text" if version == "V4" else case["source_field"]
            text = kb[doc][source] if doc != "ABSTAINED" else ""
            check(r["review_id"] == review_id(r) and r["query"] == case["query"] and r["rag_doc"] == doc
                  and r["abstained"] == str(not text) and r["article_text"] == text
                  and r["agent_draft"] == (INTRO + text if text else NO_ADVICE)
                  and r["correct"] in {"0", "1", ""}, f"Некорректная запись ручной проверки {version}")
        for kind, group in (("all", table), ("draft", [r for r in table if r["abstained"] == "False"]),
                            ("abstention", [r for r in table if r["abstained"] == "True"])):
            stats = manual if kind == "all" else manual["by_type"][kind]
            rated, good = sum(bool(r["correct"]) for r in group), sum(r["correct"] == "1" for r in group)
            check((len(group), rated, good) == (stats["assigned"], stats["reviewed"], stats["correct"])
                  and stats["accuracy"] == (good/rated if rated else None), f"Оценки {version}, {kind}")

    # Проверяем, что сводка из 9.4 обновлена после пересчета показателей.
    totals = index(rows("run_summary.csv"), "Показатель")
    final = gen["fresh_v5"]["v5"]
    manual = m["manual"]

    def share(n, total):
        return f"{n}/{total} ({n/total:.1%})" if total else "нет оценок"

    checks = {
        "Тема, макро-F1 на ручном тесте": f"{cls['gold']['selected']['macro_f1']:.4f}",
        "Подтип, сквозной макро-F1": f"{sub['methods'][sub['default']]['macro_f1']:.4f}",
        "Новый контроль, верные решения V5": share(final["Верное решение"], final["Всего"]),
        "Покрытие черновиками": share(given, len(cases)),
        "Recall@5 по автоматическим темам": f"{retrieval['test'][method]['recall@5']:.4f}",
        "Recall@3 на контроле до фильтра": f"{retrieval['control'][method]['recall@3']:.4f}",
        "Recall@3 на контроле после фильтра": f"{counts['recall@3_after_filter']:.4f}",
        "Верные решения среди оцененных": share(manual["correct"], manual["reviewed"]),
        "Без оценки": str(len(review) - manual["reviewed"]),
    }
    for k, value in checks.items():
        check(totals[k]["Результат"] == value, f"Обновите сводку в 9.4 · {k}")
    audit = (folder / "audit_summary.md").read_text(encoding="utf-8-sig").splitlines()
    check(audit[0] == f"# Метрики запуска {mode} · {env['device'].upper()} · seed {cfg['seed']}", "Заголовок audit_summary.md")
    for k, row in totals.items():
        check(f"| {k} | {row['Результат'].replace('|', '/')} |" in audit, f"Обновите audit_summary.md · {k}")

    print(f"V5 · {mode} · {env['device']} · проверенные файлы согласованы")
    if manual["reviewed"] < len(review):
        print(f"V5 · без ручной оценки {len(review) - manual['reviewed']} из {len(review)}. Остаток в review_pending.csv.")
    print(f"Черновики {given}/{len(cases)} · новых {new} · новых отказов {lost}")
    print(f"Верные ссылки на контроле {right}/{refs} из {len(ctrl)} обращений")
    print(f"Отказы вне тематики {refused}/{len(outside)} · оценок V4 {m['manual_v4']['reviewed']}/{len(v4)}, "
          f"V5 {m['manual']['reviewed']}/{len(review)}")
    for v in ("v4", "v5"):
        s = gen["fresh_v5"][v]
        print(f"{v.upper()} · на новых примерах {s['Верное решение']}/{s['Всего']} · "
              f"верных статей {s['Верная статья']}/{s['Есть инструкция']} · отказов по делу {s['Верные отказы']}/{s['Нужен отказ']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("artifacts/full_plus_v5"),
                        help="папка с metrics.json и таблицами текущего запуска")
    try:
        verify(parser.parse_args().folder)
    except KeyError as error:
        parser.exit(1, f"Проверка не пройдена. Нет поля или записи {error}. Сверьте версию и каталог запуска.\n")
    except (OSError, ValueError, TypeError, AttributeError, IndexError, ZeroDivisionError, csv.Error) as error:
        parser.exit(1, f"Проверка не пройдена. {error}\n")

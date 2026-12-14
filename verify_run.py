"""Проверка результатов одного запуска V4 без обучения и чтения весов."""
import argparse
import csv
import json
import math
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8-sig"))

    def rows(name):
        with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            check(reader.fieldnames, f"{name} пуст")
            return list(reader)

    def column(table, field):
        return {r[field] for r in table}

    config, metrics, env = map(read, ["config.json", "metrics.json", "environment.json"])
    mode = metrics["mode"]
    check("audit" in metrics, "Завершите разделы 9.3 и 9.4 в том же ядре")
    check(config["route_policy"] == "service-kb-v4", "Нужны правила V4")
    check(mode == config["mode"] and config["device"] == env["device"], "Расхождение сред")
    if mode == "full":
        check(all(metrics["checks"].values()), "Неполный запуск full")
    for name in ("run_summary.csv", "audit_summary.md", "leaderboard_classification.csv",
                 "leaderboard_ner.csv", "leaderboard_search_articles.csv", "new_scenarios.csv",
                 "presentation_examples/examples.csv", "presentation_examples/dialogues.csv"):
        check((folder / name).stat().st_size, f"Пустой файл {name}")

    gold = rows("gold_predictions.csv")
    weights = rows("selected_weights.csv")
    check(len(gold) == len(column(gold, "conversation_id")) == metrics["classification"]["gold_n"],
          "Размер ручного теста или повтор ID")
    check(sum(r["selected"] != r["gold_intent"] for r in gold) == metrics["audit"]["gold_errors"],
          "Число ошибок на ручном тесте")
    check(column(weights, "task") == {"intent", "sub_intent", "sentiment", "urgency"},
          "Пропущены задачи классификации")
    for row in weights:
        coef = [float(v) for k, v in row.items() if k != "task"]
        check(min(coef) >= 0 and math.isclose(sum(coef), 1, abs_tol=1e-6), "Веса ансамбля")

    gen = metrics["generation"]
    ab = gen["policy_ab"]
    compare = rows("policy_ab.csv")
    check("v4" in compare[0], "Нужны результаты V4")
    for row, stat in zip(compare, ab["counts"], strict=True):
        check(row == {k: str(v) for k, v in stat.items()}, "Не совпали policy_ab.csv и metrics.json")
        check(int(row["v4"]) - int(row["v3"]) == int(row["Изменение"]), "Разница V3 и V4")
    changes = rows("v4_changes.csv")
    check(len(changes) == ab["changed"], "Число изменений V4")
    route = rows("routing_ab.csv")[0]
    for key in ("n", "before", "after", "fixed", "lost"):
        check(int(route[key]) == gen["routing_total"][key], f"Маршруты, поле {key}")
    check(int(route["after"]) - int(route["before"]) == int(route["fixed"]) - int(route["lost"]),
          "Баланс изменений маршрута")

    kb = read("knowledge_base.json")
    articles = {a["id"]: a["client_text"] for a in kb}
    check(len(articles) == len(kb) == 32, "Состав базы знаний")
    cases = rows("agent_assistant_results.csv")
    check(len(cases) == len(column(cases, "conversation_id")) == gen["n"], "Число обращений")
    given = new = lost = 0
    for i, row in enumerate(cases, 2):
        doc, meta = row["rag_doc"], json.loads(row["prompt"])
        draft = doc != "ABSTAINED"
        check(row["abstained"] == str(not draft), f"Статус ответа в строке {i}")
        new += draft and not row["previous_doc"]
        lost += not draft and bool(row["previous_doc"])
        check(row["priority"] in {"P1", "P2", "P3"}, f"Приоритет в строке {i}")
        check(meta["template"] == "kb_client_v1", f"Шаблон в строке {i}")
        if draft:
            given += 1
            check(doc in articles and meta["selected_id"] == doc and row["reason"] == "ok",
                  f"ID статьи в строке {i}")
            check(meta["prefix"] == "Thanks for contacting support." and meta["source_field"] == "client_text"
                  and meta["refusal"] is None and float(row["groundedness"]) == 1, f"Источник в строке {i}")
            check(row["agent_draft"] == meta["prefix"] + " " + articles[doc],
                  f"Текст расходится с источником в строке {i}")
        else:
            check(meta["selected_id"] is None and meta["refusal"] == row["reason"]
                  and row["reason"] != "ok" and not row["groundedness"], f"Отказ в строке {i}")
            check(row["agent_draft"] == "I need more information to confirm the right procedure. "
                  "A support specialist should review this request.", f"Текст отказа в строке {i}")
    check((given, len(cases) - given) == (gen["answered"], gen["abstained"]), "Число ответов")
    check((new, lost) == (ab["new_drafts"], ab["new_refusals"]), "Изменения числа ответов")

    ctrl = rows("draft_control.csv")
    right = sum(r["chosen"] in r["expected"].split(",") for r in ctrl)
    refs = sum(bool(r["chosen"]) for r in ctrl)
    counts = gen["article_control"]
    check((len(ctrl), refs, right) == (counts["n"], counts["answers"], counts["correct_sources"]),
          "Контрольные статьи")
    outside = rows("ood_control.csv")
    refused = sum(r["abstained"] == "True" for r in outside)
    check((len(outside), refused) == (gen["ood"]["n"], gen["ood"]["abstained"]), "Отказы вне тематики")

    def check_series(group_name, expected_size):
        check(group_name in gen, f"Пропущена проверка {group_name}")
        checks = rows(f"{group_name}_cases.csv")
        check(column(checks, "version") == {"v3", "v4"}, "Состав версий контрольной серии")
        variants = [column([r for r in checks if r["version"] == v], "query") for v in ("v3", "v4")]
        check(variants[0] == variants[1], f"Разные входы V3 и V4 в {group_name}")
        for version in ("v3", "v4"):
            group = [r for r in checks if r["version"] == version]
            check(len(group) == len(column(group, "query")) == expected_size,
                  f"Число или состав контрольных примеров {group_name}")
            check(all({r["eligible"], r["must_refuse"]} == {"True", "False"} for r in group),
                  f"Признак обязательного отказа в контрольной серии {version}")
            eligible = [r for r in group if r["eligible"] == "True"]
            negatives = [r for r in group if r["must_refuse"] == "True"]
            obs = gen[group_name][version]
            check(len(eligible) + len(negatives) == len(group) and
                  len(eligible) == obs["Есть инструкция"] and len(negatives) == obs["Нужен отказ"],
                  "Размер контрольной серии")
            correct = sum(bool(r["article"]) and r["article"] in r["expected_docs"].split(",") for r in eligible)
            missing = sum(not r["article"] for r in eligible)
            check(correct == obs["Верная статья"] and missing == obs["Пропущенные ответы"]
                  and len(eligible) - correct - missing == obs["Ошибочная статья"]
                  and sum(not r["article"] for r in negatives) == obs["Верные отказы"],
                  f"Решения в контрольной серии {version}")
        return variants[0]
    regression = check_series("holdout", 45)
    final = check_series("confirm", 50)
    check(final.isdisjoint(regression), "Примеры в разделах 6.10 и 6.11 пересекаются")

    review, pending = rows("review_to_complete.csv"), rows("review_pending.csv")
    manual = metrics["manual"]
    check(len(review) == len(column(review, "review_id")) == manual["assigned"], "Задания на проверку")
    check(column(review, "correct") <= {"0", "1", ""}, "Неизвестная ручная оценка")
    check(column(review, "conversation_id") <= column(cases, "conversation_id"), "Номера диалогов в ручной проверке")
    check([r for r in review if not r["correct"]] == pending, "Состав review_pending.csv")
    check(len(review) - len(pending) == manual["reviewed"] and
          sum(r["correct"] == "1" for r in review) == manual["correct"], "Ручные оценки")
    print(f"V4 · {mode} · {env['device']} · проверенные файлы согласованы")
    print(f"Черновики {given}/{len(cases)} · новых {new} · новых отказов {lost}")
    print(f"Верные ссылки на контроле {right}/{refs} из {len(ctrl)} обращений")
    print(f"Отказы вне тематики {refused}/{len(outside)} · ручных оценок {manual['reviewed']}/{len(review)}")
    final_stats = gen["confirm"]["v4"]
    print(f"Раздел 6.11 · верных статей {final_stats['Верная статья']}/{final_stats['Есть инструкция']} · "
          f"обоснованных отказов {final_stats['Верные отказы']}/{final_stats['Нужен отказ']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("artifacts/full_plus_v4"),
                        help="папка с metrics.json и таблицами текущего запуска")
    try:
        verify(parser.parse_args().folder)
    except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error) as error:
        parser.exit(1, f"Проверка не пройдена. {error}\n")

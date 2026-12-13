"""Проверка результатов без переобучения. Пример: python verify_run.py artifacts/full"""
import csv
import json
import math
import sys
from pathlib import Path

def check(ok, text):
    if not ok:
        raise ValueError(text)

def check_routes(label, records, expected, stats, config, prediction=None):
    """Пересчитывает оба маршрута по одной выгрузке с одинаковым набором целей."""
    queues = config["routes"]
    first = config["review_route"]
    allowed = set(queues.values()) | {first}
    counts = dict(n=len(records), before=0, after=0, fixed=0, lost=0, first_line=0)
    for i, (row, target) in enumerate(zip(records, expected, strict=True), 2):
        context = f"{label}, строка {i}"
        old, new, why = row["previous_route"], row["route"], row["route_reason"]
        check(old in allowed and new in allowed, f"{context}. Незнакомый отдел")
        check(why in {"direct", "product", "outside_service", "low_confidence", "no_service", "invalid_input"},
              f"{context}. Неизвестная причина маршрута")
        check((new != first) == (why in {"product", "direct"}), f"{context}. Неверный маршрут")
        if why == "direct":
            check(old == new, f"{context}. Прямое назначение изменилось")
        if why in {"product", "no_service", "low_confidence"}:
            check(old == first, f"{context}. Ошибка предыдущего маршрута")
        check(row["abstained"] in {"True", "False"} and (why == "direct" or row["abstained"] == "True"),
              f"{context}. Инструкция недопустима для этого основания")
        if prediction:
            candidate = queues[row[prediction]]
            check(old in (first, candidate) and new in (first, candidate),
                  f"{context}. Назначенный отдел противоречит прогнозу")
            confidence = float(row["intent_conf"])
            check(0 <= confidence <= 1, f"{context}. Неверная уверенность в теме")
            if old != first or new != first:
                check(confidence >= config["min_intent_conf"], f"{context}. Назначение ниже порога")
        if "expected_route" in row:
            check(row["expected_route"] == target, f"{context}. Подменён ожидаемый отдел")
        before, after = old == target, new == target
        counts["before"] += before
        counts["after"] += after
        counts["fixed"] += after and not before
        counts["lost"] += before and not after
        counts["first_line"] += new == first
    for key, value in counts.items():
        check(stats.get(key) == value, f"{label}. Метрика {key} не совпадает с CSV")

def check_remaining(metrics, expected_size):
    """Для §6.7 доступны только агрегаты. Проверяем размер и согласованность переходов."""
    n, before, after, fixed, lost = (metrics.get(k) for k in ("n", "before", "after", "fixed", "lost"))
    check(n == expected_size and n > 0, "Размер остатка не соответствует тесту классификаторов")
    check(all(type(x) is int and 0 <= x <= n for x in (before, after, fixed, lost)),
          "Счётчики оставшейся части вне допустимого диапазона")
    check(fixed <= n - before and lost <= before and after == before + fixed - lost,
          "Не сходится баланс маршрутов оставшейся части теста")

def verify(root):
    def read(name):
        return json.loads((root/name).read_text(encoding="utf-8"))
    def rows(name):
        with (root/name).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    report = read("metrics.json")
    config = read("config.json")
    check(config["mode"]==report["mode"],"Профили не совпадают")
    kb = {a["id"]:a for a in read("knowledge_base.json")}
    check(len(kb)==32 and len(config["routes"])==10,"Неполная база или карта очередей")
    test = rows("agent_assistant_results.csv")
    gen = report["generation"]
    check(len(test)==gen["n"]==len({r["conversation_id"] for r in test}),"Проверьте размер CSV и дубли")
    manifest = rows("conversations_labeled.csv")
    index = {x["conversation_id"]:x["split"] for x in manifest}
    labels = {x["conversation_id"]:x["intent"] for x in manifest}
    check(len(index)==len(manifest),"Повтор conversation_id между сплитами")
    gold = rows("gold_predictions.csv")
    check(len(gold)==report["data"]["gold_test"] and not any(g["conversation_id"] in index for g in gold),
          "Утечка или неполный gold")
    answered=0
    for row in test:
        check(index.get(row["conversation_id"])=="test","В выгрузке оказался не тестовый диалог")
        check(labels[row["conversation_id"]] == row["silver_intent"], "Метка темы расходится с разбиением")
        check(row["abstained"] in ("True","False"),"Проверьте флаг отказа")
        if row["abstained"]=="True":
            check(row["rag_doc"]=="ABSTAINED" and not row["groundedness"],"Отказ получил оценку или ссылку")
            continue
        answered+=1
        doc = kb[row["rag_doc"]]
        check(row["intent"] in doc["intents"] and row["route"]==doc["route"],"Конфликт статьи и темы")
        check(row["agent_draft"]=="Thanks for contacting support. "+doc["client_text"],"Изменён черновик")
        check(row["rag_doc"]==json.loads(row["rag"])[0][0],"Источник вне первой позиции")
    check(answered==gen["answered"] and math.isclose(answered/len(test),gen["coverage"]),"Несогласованные числа")
    routes=config["routes"]
    routed_without=0
    route_hits=0
    for row in test:
        refusal=row["abstained"]=="True"
        check(row["action"]==("manual_review" if refusal else "check_draft"), "Действие не соответствует решению")
        check(row["route"] in (routes[row["intent"]],config.get("review_route","Ручной разбор первой линией")),"Неверное назначение отдела")
        routed_without += int(refusal and row["route"]==routes[row["intent"]])
        route_hits += int(row["route"]==routes[row["silver_intent"]])
    check(routed_without==gen["routed_without_draft"] and
          math.isclose(route_hits/len(test),gen["route_match_silver"]), "Метрики маршрутизации не соответствуют CSV")
    ood=rows("ood_control.csv")
    check(len(ood)==gen["ood"]["n"] and sum(r["abstained"]=="True" for r in ood)==gen["ood"]["abstained"],
          "Метрика отказов не соответствует CSV")
    if "route_policy" in config or "routing_comparison" in gen or "previous_route" in test[0]:
        check(bool(config.get("route_policy")) and "routing_comparison" in gen, "Нет версии или сравнения маршрутов")
        check_routes("Корпус", test, [routes[r["silver_intent"]] for r in test],
                     gen["routing_comparison"], config, "intent")
        check_routes("Посторонние запросы", ood, [config["review_route"]] * len(ood),
                     gen["ood"]["routing"], config)
        probes = rows("scenario_predictions.csv")
        scenarios = report["classification"]["synthetic_probes"]
        check_routes("Авторские сценарии", probes, [routes[r["intent"]] for r in probes],
                     scenarios["routing"], config, "pred_intent")
        check(scenarios["n"] == len(probes) and scenarios["route_correct"] == scenarios["routing"]["after"],
              "Итог по авторским сценариям расходится с маршрутами")
        if "routing_remaining" in gen:
            check_remaining(gen["routing_remaining"], report["classification"]["silver_n"] - len(test))
    control=rows("draft_control.csv")
    summary=gen["article_control"]
    check(len(control)==summary["n"] and sum(r["abstained"]=="False" for r in control)==summary["answers"] and
          sum(r["chosen"] in r["expected"].split(",") for r in control)==summary["correct_sources"],
          "Метрики по статьям не соответствуют CSV")
    for group in ("test","control"):
        for method,s in report["retrieval"][group].items():
            for kind in ("hit","recall"):
                scores=[s[f"{kind}@{k}"] for k in (1,3,5)]
                check(0<=scores[0]<=scores[1]<=scores[2]<=1,f"Неверная {kind} для {method}")
            for k in (1,3,5):
                check(s[f"recall@{k}"]<=s[f"hit@{k}"]+1e-10,"Полнота выше доли попаданий")
    ner=report["ner"]["test_silver"]
    if ner:
        exact=2*ner["tp"]/max(1,2*ner["tp"]+ner["fp"]+ner["fn"])
        check(math.isclose(exact,ner["micro_f1"]),"Ошибка F1 NER")
    if report["mode"]=="full":
        check(all(report["checks"].values()),"Часть этапов full пропущена. Проверьте модули и модели.")
    print("Согласованность проверена.",report["mode"],"Обращений",len(test),"Черновиков",answered)
    return report

if __name__=="__main__":
    verify(Path(sys.argv[1] if len(sys.argv)>1 else "artifacts/full"))

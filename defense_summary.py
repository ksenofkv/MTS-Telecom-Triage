"""Формирует краткую таблицу результатов из выбранного запуска для сверки слайдов."""
import sys
from pathlib import Path
from verify_run import verify

def route_summary(report):
    """В прежних запусках сравнение маршрутизации ещё не записывалось."""
    g = report["generation"]
    if "routing_comparison" not in g:
        return []
    probes = report["classification"]["synthetic_probes"]
    comparisons = [
        ("Обращения с проверкой черновика", g["routing_comparison"]),
        ("Авторские сценарии", probes["routing"]),
        ("Посторонние вопросы", g["ood"]["routing"]),
    ]
    if "routing_remaining" in g:
        comparisons.append(("Остальные диалоги теста", g["routing_remaining"]))
    lines = ["", "## Как изменился выбор отдела", "",
             "Для каждого запроса обе версии правил используют один и тот же прогноз модели. "
             "В таблице показано число назначений, совпавших с ожидаемым маршрутом.", "",
             "| Набор | Запросов | До | После | Исправлено | Новых ошибок |",
             "|---|---:|---:|---:|---:|---:|"]
    for label, s in comparisons:
        lines.append(f"| {label} | {s['n']} | {s['before']} | {s['after']} | {s['fixed']} | {s['lost']} |")
    lines += ["", "Для постороннего вопроса верный маршрут — первая линия. "
              "Отказ от инструкции учитывается отдельно. Ожидаемые отделы в авторских сценариях заданы заранее. "
              "Для диалогов корпуса отдел определён по автоматической метке темы."]
    if "routing_remaining" in g:
        lines += ["", "В остальных диалогах теста оценивали только выбор отдела. "
                  "Статьи и черновики для этой части не проверяли. Сохранены только суммарные результаты."]
    return lines

def render(r):
    cls = r['classification']
    ner = r['ner']
    g = r['generation']
    a = g['article_control']
    ret = r['retrieval']
    best = ret['selected']
    t = ret['test'][best]
    ctl = ret['control'][best]
    latency = r['latency']
    def num(x): return ('%.3f' % x).replace('.',',') if x is not None else 'нет оценки'
    def count(x): return f"{x:,}".replace(",", " ")
    text = [f"# Метрики защиты. Профиль {r['mode']}, устройство {latency['device']}",'']
    if r['mode']=='baseline':
        text += ["В этом запуске использован линейный классификатор. Результаты ансамбля с DistilBERT "
                 "можно получить в профиле full.", ""]
    elif r['mode']!='full':
        text += ["Сокращённый запуск. Перед финальной защитой обновите сводку после выполнения профиля full.",""]
    text += [f"Из {count(r['data']['conversations'])} диалогов в обработку взято {count(r['data']['selected'])}. "
             f"Тему проверяли по ручной разметке на {cls['gold_n']} отложенных диалогах. Для сравнения по автоматическим меткам использовано {cls['silver_n']} общих тестовых примеров.",
             "", "## Классификация", "",
             "| Метод | Тема, ручной тест | Тема, авто | Продукт, авто | Тон, авто | Срочность, авто |",
             "|---|---:|---:|---:|---:|---:|"]
    for k,m in cls['gold'].items():
        auto=cls['silver'].get(k,{})
        values=' | '.join(num(auto[task]['macro_f1']) if task in auto else '—' for task in ('intent','sub_intent','sentiment','urgency'))
        text.append(f"| {k} | {num(m['macro_f1'])} | {values} |")
    text+=["","Все показатели в таблице — macro-F1. В строке selected показан вариант с весами, подобранными на валидации. "
           "При нулевом весе трансформера используется только линейная модель.",""]
    if cls.get("paired_ci95"):
        lo,hi=cls["paired_ci95"]
        text.append(f"95%-й интервал разности macro-F1 DistilBERT и базовой модели на ручном тесте от {num(lo)} до {num(hi)}.")
    text+=["","## Сущности и поиск",""]
    if ner['test_silver']:
        n=ner['test_silver']
        text.append(f"NER. Строгий entity-level micro-F1 равен {num(n['micro_f1'])} на {n['n_texts']} репликах со слабыми метками. "
                    f"В демонстрации используется {ner['inference']}.")
    text+=["",f"По MRR на валидации выбран {best}. На тесте по автоматической теме получили Recall@5 {num(t['recall@5'])}, "
           f"Hit@5 {num(t['hit@5'])} и MRR {num(t['mrr'])}. На {a['n']} авторских сценариях с ID статей Recall@5 равен {num(ctl['recall@5'])}.",
           "", "## Результат ассистента","",
           f"- Обработано запросов — {g['n']}. Число черновиков — {g['answered']}, отказов — {g['abstained']}.",
           f"- В {g['routed_without_draft']} случаях без черновика оператор получил рекомендацию отдела. "
           f"Доля совпадений маршрута с автоматической разметкой на всей выборке равна {num(g['route_match_silver'])}.",
           f"- Доля дословных совпадений с полем статьи среди черновиков равна {num(g['grounded_exact_answered'])}.",
           f"- Контрольных примеров — {a['n']}, выданных черновиков — {a['answers']}, ссылок на подходящую статью — {a['correct_sources']}.",
           f"- Отказов на посторонних запросах получено {g['ood']['abstained']} из {g['ood']['n']}.",
           f"- Задержка после прогрева на {latency['device']}, p50 {latency['p50_ms']:.1f} мс и p95 {latency['p95_ms']:.1f} мс.",
           f"- Вручную проверено {r['manual']['reviewed']} из {r['manual']['assigned']} решений. Доля верных — {num(r['manual']['accuracy'])}."]
    text += route_summary(r)
    text += ["", "Перед записью видео сопоставьте эти результаты со слайдами о черновиках, исходах диалогов, классификации, NER, поиске и итогах. "
           "Результаты по старым метрикам нельзя напрямую сопоставлять с исправленным расчётом. Выбор статьи и смысловую полезность черновика проверяйте отдельно."]
    return ('\n'.join(text)+'\n').replace('Доля верных — нет оценки.', 'Доля верных пока не оценена.')

if __name__=="__main__":
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'artifacts/full')
    out=root/'defense_summary.md'
    out.write_text(render(verify(root)),encoding='utf-8')
    print(out)

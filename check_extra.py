"""Запустите после раздела 6 одним вызовом %run -i check_extra.py в том же ядре."""
from pathlib import Path
import json
import csv

def run_extra():
    if not callable(globals().get("process_batch")):
        raise RuntimeError("Выполните разделы 0–6, затем %run -i check_extra.py в том же ядре.")
    questions=json.loads(Path("docs/baseline_400/additional_queries.json").read_text(encoding="utf-8"))
    results=process_batch([q["query"] for q in questions])
    rows=[]
    for q,r in zip(questions,results,strict=True):
        contract(r)
        expected=REVIEW_ROUTE if q["avoid_profile"] else ROUTES[q["intent"]]
        rows.append(dict(query=q["query"],expected=expected,previous_route=r["previous_route"],route=r["route"],
                         after_abstained=r["abstained"],route_reason=r["route_reason"]))
    for outside in (False,True):
        group=[r for r in rows if (r["expected"]==REVIEW_ROUTE)==outside]
        print("Посторонние вопросы" if outside else "Профильные обращения",len(group))
        print("Верно прежде",sum(r["expected"]==r["previous_route"] for r in group),
              "теперь",sum(r["expected"]==r["route"] for r in group),
              "отказов от инструкции",sum(r["after_abstained"] for r in group))
    with (OUT/"additional_results.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":
    run_extra()

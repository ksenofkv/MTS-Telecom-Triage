"""Проверка всех ячеек V5 на временных синтетических данных. Для оценки качества используйте Talkmap."""
import contextlib
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "MTS_Triage_V5.ipynb"


def make_input(path, gold_ids):
    # Идентификаторы нужны для проверки разбиения. Ни одной исходной реплики Talkmap здесь нет.
    examples = [
        "My phone has no signal and cannot make calls.", "I need a data plan with more GB.",
        "I need to dispute an extra charge on my bill.", "My SIM card has been lost.",
        "How much is roaming in Spain?", "I would like to upgrade my plan.",
        "My screen is cracked and I need a repair.", "The VPN keeps disconnecting.",
        "I'm interested in buying a new phone.", "My network will not connect to my tablet.",
        "Where is my number transfer?", "I cannot access my cloud storage.",
        "I have an issue with my mobile wallet.", "Can I subscribe to mobile TV?",
        "My bill has two unauthorized payments.", "How can I set up a new phone?",
        "The battery drains really fast.", "How can I reset my password?",
    ]
    endings = [" I am frustrated.", " Thanks, this is great!", " Help now!", " No rush.", " This is urgent.", "", " I am angry."]
    ids = sorted(gold_ids) + [hashlib.sha256(f"demo-{i}".encode()).hexdigest()[:32] for i in range(3300)]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["speaker", "date_time", "text", "conversation_id"])
        for i, cid in enumerate(ids):
            text = examples[i % len(examples)] + endings[i % len(endings)] + f" case {i}"
            writer.writerow(["client", "2025-01-01 11:10:01", text, cid])
            writer.writerow(["agent", "2025-01-01 11:10:02", "I will look into this.", cid])


def run():
    if not __debug__:
        raise SystemExit("Запустите Python без флага -O, чтобы работали проверки assert.")
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    if len(code) != 73:
        raise SystemExit("Изменилось число ячеек. Проверьте соответствие теста ноутбуку.")
    with tempfile.TemporaryDirectory(prefix="triage-") as tmp, contextlib.chdir(tmp):
        path = Path(tmp) / "sample.csv"
        path.touch()  # Ячейка 0.2 проверяет путь до создания тестовых записей.
        os.environ.update(TRIAGE_DATA=str(path), TRIAGE_MODE="baseline", TRIAGE_BASELINE_LARGE="0",
                          TRIAGE_PROGRESS="0", MPLBACKEND="Agg", HF_HUB_OFFLINE="1", TRIAGE_DEB_BS="8")
        scope = {"__name__": "__main__"}
        print("Техническая проверка 73 ячеек на синтетических данных, без GPU и загрузки моделей.", flush=True)
        for i, src in enumerate(code, 1):
            if src.startswith("# 1.1. Загрузка"):
                make_input(path, scope["GOLD_IDS"])
            if i == 6 and not path.stat().st_size:
                raise RuntimeError("Не создан тестовый CSV. Проверьте порядок ячеек.")
            log = io.StringIO()
            try:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    exec(compile(src, f"cell_{i}.py", "exec"), scope)
            except Exception:
                print(f"Ошибка в ячейке {i}. {src.splitlines()[0]}", file=sys.stderr)
                print(log.getvalue()[-1200:], file=sys.stderr)
                raise
        output = Path(scope["OUT"])
        for name, value in [("knowledge_base.json", scope["KB"]), ("control_60.json", scope["v5_sealed"])]:
            if value != json.loads((ROOT / "docs" / name).read_text(encoding="utf-8")):
                raise ValueError(f"{name} расходится с содержимым ноутбука")
        result = subprocess.run([sys.executable, str(ROOT / "verify_run.py"), str(output)], capture_output=True)
        if result.returncode:
            sys.stderr.buffer.write(result.stdout + result.stderr)
            raise SystemExit(result.returncode)
        print("Готово. 73 ячейки, база знаний, контрольные запросы и выгрузки прошли проверку.")


if __name__ == "__main__":
    run()

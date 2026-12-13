"""Настройка отдельного ядра проекта. Примеры запуска приведены в README.md."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"
LAB = "jupyterlab>=4.2,<5"

# Проверяем импорты в отдельном процессе, чтобы исключить старые модули из памяти ядра.
PROBE = r'''
import sys
import torch
import huggingface_hub
import transformers
import sentence_transformers
from transformers.models.distilbert.modeling_distilbert import DistilBertModel, DistilBertForTokenClassification
from sentence_transformers import SentenceTransformer
from importlib.metadata import version
print("Интерпретатор", sys.executable)
print("PyTorch", torch.__version__, "· CUDA", torch.version.cuda, "· GPU", torch.cuda.device_count())
print("Transformers", transformers.__version__, "· Sentence Transformers", sentence_transformers.__version__)
print("Hugging Face Hub", huggingface_hub.__version__, "· JupyterLab", version("jupyterlab"))
if sys.argv[1] == "cu128":
    if torch.version.cuda != "12.8" or not torch.cuda.is_available():
        raise SystemExit("CUDA 12.8 недоступна. Проверьте драйвер через nvidia-smi и видимость видеокарт.")
    print("Основная видеокарта", torch.cuda.get_device_name(0))
    x = torch.tensor([2., 3.], device="cuda:0")
    if float((x * x).sum().item()) != 13:
        raise SystemExit("Ошибка проверочного вычисления на GPU.")
    print("Вычисление на GPU выполнено.")
print("Импорт DistilBERT и Sentence Transformers прошёл успешно.")
'''

def execute(args, env):
    subprocess.run([str(x) for x in args], cwd=ROOT, env=env, check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Отдельная среда для CPU")
    parser.add_argument("--check", action="store_true", help="Только проверить уже установленную среду")
    parser.add_argument("--no-launch", action="store_true", help="Завершить после установки и проверки")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise SystemExit("Запустите скрипт через 64-разрядный Python 3.12.")
    tag = "cpu" if args.cpu else "cu128"
    target = ROOT / (".venv_mts_" + tag)
    exe = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if target.is_symlink() or (hasattr(target, "is_junction") and target.is_junction()):
        raise SystemExit("Каталог окружения не должен быть ссылкой.")
    if not REQUIREMENTS.is_file():
        raise SystemExit("Сохраните setup_mts.py в папку проекта рядом с requirements.txt.")
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    if not target.exists() and not args.check:
        print("Создаём отдельное окружение", target, flush=True)
        execute([sys.executable, "-I", "-m", "venv", target], env)
    if not (target / "pyvenv.cfg").is_file() or not exe.is_file():
        raise SystemExit(f"Окружение {target} отсутствует или повреждено. Проверьте каталог.")
    env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
    def module(*command):
        execute([exe, "-I", "-m", *command], env)
    execute([exe, "-I", "-c",
             "import sys; from pathlib import Path; "
             "assert sys.version_info[:2]==(3,12) and sys.prefix!=sys.base_prefix "
             "and Path(sys.prefix).resolve()==Path(sys.argv[1]).resolve(), 'Проверьте окружение'",
             target], env)
    if not args.check:
        print("Устанавливаем PyTorch в", target, flush=True)
        module("pip", "install", "torch==2.7.1+" + tag, "--index-url",
               "https://download.pytorch.org/whl/" + tag)
        module("pip", "install", "-r", REQUIREMENTS, LAB, "torch==2.7.1+" + tag)
    module("pip", "check")
    execute([exe, "-I", "-c", PROBE, tag], env)
    if args.check:
        return
    title = "MTS Triage (CPU)" if args.cpu else "MTS Triage (CUDA 12.8)"
    module("ipykernel", "install", "--sys-prefix", "--name", "mts-triage-" + tag,
           "--display-name", title)
    print("Выберите ядро", title, flush=True)
    if not args.no_launch:
        env["TRIAGE_MODE"] = "lite" if args.cpu else "full"
        module("jupyterlab")

if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Запуск остановлен. Код {exc.returncode}. Причина указана выше.") from None

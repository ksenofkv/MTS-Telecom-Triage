# Помощник оператора телеком-поддержки

**Хакатон МИФИ × МТС · NLP Engineer · Intelligent Telecom Support Ticket Triage**

[Ноутбук](MTS_Project.ipynb) · **[Видеозащита](https://disk.yandex.ru/i/2eQjpUX2HuSmTg)** · [Презентация PDF](docs/presentation.pdf) · [PowerPoint](MTS_presentation.pptx) · [Архитектура](docs/architecture.pdf) · [Запуск](#как-запустить) · [Файлы проекта](#структура-репозитория)

Помощник читает переписку на английском языке, определяет срочность обращения и выбирает отдел. Если в базе знаний есть подходящая инструкция, оператор получает черновик ответа со ссылкой на статью. Решение об отправке остается за оператором.

## Как работает помощник

![От сообщения клиента до карточки оператора. Помощник определяет отдел и приоритет, проверяет статью и при необходимости повторяет поиск. Оператор получает черновик со ссылкой на источник или причину отказа.](docs/images/workflow.png)

## Пример обращения

> I found an extra charge on my bill. It says data roaming in Spain, but I had mobile data turned off.

Клиент оспаривает плату за роуминг в Испании. Помощник выделяет место поездки (Spain), выбирает отдел **«Расчеты и платежи»** и приоритет **P2**. По статье KB-BILL-01 он предлагает уточнить, какое списание клиент видит в счете и за какую дату.

> Thanks for contacting support. Which charge and billing date appear on your itemized bill? We can check whether an add-on or roaming charge applies.

[Другие сценарии](docs/examples.md) · [17 карточек оператора](docs/examples.csv)

## Архитектура проекта

![Обучение моделей, обработка сообщения и карточка оператора](docs/images/architecture.png)

1. **Контекст.** В ходе разговора учитываем до шести последних реплик клиента. При обучении используем до шести первых реплик каждого диалога.
2. **Классификация.** TF-IDF + SGD, DistilBERT и DeBERTa-v3-base определяют тему, продукт, тональность и срочность. Для каждой задачи подбираем [веса моделей](docs/benchmarks/weights.csv) на валидации. Отдельная модель DistilBERT выделяет период, сумму или объем, устройство, услугу и место.
3. **Поиск.** По 32 статьям ищем совпадения слов с помощью TF-IDF и близость по смыслу с помощью MiniLM. Оба способа имеют одинаковый вес. Подтип обращения определяет MiniLM + SGD.
4. **Маршрут и ответ.** Помощник выбирает один из десяти отделов или первую линию, назначает приоритет P1–P3 и проверяет, подходит ли инструкция. При необходимости повторяет поиск. Если подтвердить ответ не удалось, оператор видит маршрут и причину отказа.

[База знаний](docs/knowledge_base.json)

## Данные и результаты

В [корпусе Talkmap](https://huggingface.co/datasets/talkmap/telecom-conversation-corpus) 220 091 диалог. Для эксперимента отобрали 90 080. Все реплики одного разговора оставили в одной выборке. Для ручной проверки темы исключили из обучения 140 разговоров. Из них 67 использовали для настройки, 73 оставили для теста.

### Классификация

В таблице приведен макро-F1 на 8 000 диалогах с автоматической разметкой. Для каждой задачи веса моделей зафиксировали до проверки на тесте.

| Задача | TF-IDF + SGD | DistilBERT | DeBERTa | Выбор по валидации |
|---|---:|---:|---:|---:|
| Тема | 0,8410 | 0,9298 | 0,9471 | **0,9332** |
| Категория продукта | 0,8911 | 0,8483 | 0,9145 | **0,9227** |
| Тональность | 0,8923 | 0,9682 | 0,9870 | **0,9870** |
| Срочность | 0,8211 | 0,8651 | 0,9450 | **0,9453** |

На ручном тесте ансамбль верно определил тему в 59 из 73 диалогов. Макро-F1 составил **0,8028** у ансамбля, 0,8248 у базовой модели и 0,8457 у правил. На этой выборке преимущество ансамбля не подтвердилось.

### Проверка работы помощника

| Что проверяли | Результат |
|---|---|
| Сущности, точное совпадение типа и границ | Микро-F1 0,9516 на 1 400 репликах с авторазметкой и 0,9091 на 12 авторских фразах |
| Поиск статей | Recall@5 0,3914 на 8 000 диалогах по теме. Recall@3 0,9808 после фильтра по теме на 26 запросах с заданными статьями |
| Выбор отдела | 7 113 из 8 000 по автоматической разметке и 56 из 73 по ручной |
| Черновики | 173 на 400 диалогов. Во всех 173 текст инструкции совпал с источником |
| Ручная оценка | Одобрены 24 из 27 проверенных решений. Три черновика ждут оценки |
| Время обработки на RTX 3090 | Медиана 47,8 мс, 95-й процентиль 55,0 мс на 40 запросах после прогрева |

При определении [подтипа](docs/benchmarks/subtypes.csv) на 43 запросах макро-F1 составил 0,2538 с предсказанной темой и 0,8625 с верной темой. Ошибка в теме сужает список подходящих статей.

**Главное ограничение – выбор статьи.** На [60 новых сценариях](docs/control_60.json) помощник принял 35 верных решений. Из 45 запросов с подходящей инструкцией он выбрал верную статью в 22 случаях, ошибся в двух и пропустил 21 ответ. Из 15 обязательных отказов верны 13. Совпадение текста со статьей само по себе не гарантирует, что совет подходит клиенту.

Время указано по выводам ячеек 7.2 и 9.4 [ноутбука](MTS_Project.ipynb). В [сводке](docs/benchmarks/run_summary.csv) приведен другой замер – 55,3 и 61,8 мс.

[Сравнение моделей и разбор метрик](docs/benchmarks/README.md)

## Как запустить

Чтобы посмотреть готовые результаты, откройте [ноутбук](MTS_Project.ipynb). В разделах 7.5–7.8 приведены примеры диалогов, в 9.4 – итоговая таблица.

### Клонирование репозитория

Если проект уже есть на компьютере, откройте Git Bash в его корневой папке и пропустите этот шаг.

Для первого запуска откройте Git Bash в папке, где хотите сохранить проект, и выполните команды.

```bash
git clone https://github.com/ksenofkv/MTS-Telecom-Triage.git
cd MTS-Telecom-Triage
```

### Установка и запуск на Windows

Для полного запуска нужны Python 3.12 и видеокарта NVIDIA с поддержкой CUDA. Выполните команды в корне проекта.

```bash
py -3.12 -m venv .venv_mts
source .venv_mts/Scripts/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -c constraints-win-py312.txt
python -m pip check
python -m ipykernel install --user --name mts-triage --display-name "MTS Triage"
CUDA_VISIBLE_DEVICES=0 TRIAGE_MODE=full python -m jupyterlab
```

Откройте MTS_Project.ipynb, выберите ядро **MTS Triage** и выполните **Restart Kernel and Run All Cells**. Ноутбук загружает недостающие данные и модели. Если telecom_200k.csv уже есть, положите его в корень проекта или в data/.

После раздела 9.4 откройте второе окно Git Bash в корне проекта и проверьте выгрузки.

```bash
py -3.12 verify_run.py artifacts/full_plus_v5
```

**Сохраните artifacts/ для повторного запуска.** В опубликованном прогоне DistilBERT, DeBERTa и модель извлечения сущностей загружены из кеша. Локальные данные, веса и окружения в Git не входят.

[Инструкция для PowerShell и Linux, режимы запуска и ручная проверка](docs/reproduce.md)

## Структура репозитория

| Каталог | Содержание |
|---|---|
| Корень проекта | Ноутбук, презентация, README, зависимости и скрипты проверки |
| [docs/](docs/) | Архитектура, материалы защиты, примеры и инструкция запуска |
| [docs/images/](docs/images/) | Схемы архитектуры и обработки обращения |
| [docs/benchmarks/](docs/benchmarks/) | Сравнение моделей и результаты полного запуска |
| [example_lite/](example_lite/) | Отдельный пример сокращенного запуска на CPU |

<details>
<summary>Назначение всех 46 файлов</summary>

**Корень проекта**

- [MTS_Project.ipynb](MTS_Project.ipynb) – код, обучение, демонстрация и оценка.
- [MTS_presentation.pptx](MTS_presentation.pptx) – презентация для защиты.
- [README.md](README.md) – описание проекта и быстрый запуск.
- [requirements.txt](requirements.txt) и [constraints-win-py312.txt](constraints-win-py312.txt) – библиотеки и ограничения версий для Windows.
- [requirements-smoke.txt](requirements-smoke.txt) и [smoke_test.py](smoke_test.py) – зависимости и проверка 73 ячеек на синтетических данных. Параметр NOTEBOOK должен указывать на MTS_Project.ipynb.
- [verify_run.py](verify_run.py) – сверка выгрузок, маршрутов, источников и ручных оценок.
- [setup_mts.py](setup_mts.py) – прежний установщик с PyTorch 2.7.1. Для текущих зависимостей используйте команды выше с PyTorch 2.10.0.
- [.gitignore](.gitignore) и [.gitattributes](.gitattributes) – исключения для локальных файлов и правила обработки файлов в Git.

**Документация и материалы защиты**

- [reproduce.md](docs/reproduce.md) – окружение, режимы работы, кеш и проверка.
- [architecture.pdf](docs/architecture.pdf), [architecture.png](docs/images/architecture.png) и [workflow.png](docs/images/workflow.png) – описание системы, общая схема и порядок обработки сообщения.
- [presentation.pdf](docs/presentation.pdf), [presentation.pptx](docs/presentation.pptx) и [speech.md](docs/speech.md) – слайды в двух форматах и текст выступления.
- [examples.md](docs/examples.md) и [examples.csv](docs/examples.csv) – разбор диалогов и таблица карточек.
- [knowledge_base.json](docs/knowledge_base.json) и [control_60.json](docs/control_60.json) – копии статей и контрольных запросов из ноутбука.

**Полный запуск в docs/benchmarks/**

- [README.md](docs/benchmarks/README.md) и [run_summary.csv](docs/benchmarks/run_summary.csv) – описание метрик и сводка.
- [classification.csv](docs/benchmarks/classification.csv) и [weights.csv](docs/benchmarks/weights.csv) – сравнение классификаторов и веса моделей.
- [ner.csv](docs/benchmarks/ner.csv), [retrieval.csv](docs/benchmarks/retrieval.csv) и [subtypes.csv](docs/benchmarks/subtypes.csv) – качество извлечения сущностей, поиска и определения подтипов.
- [checks.csv](docs/benchmarks/checks.csv) – маршруты, черновики, отказы и ручная проверка.

**Пример запуска на CPU в example_lite/**

- [config.json](example_lite/config.json), [metrics.json](example_lite/metrics.json) и [defense_summary.md](example_lite/defense_summary.md) – настройки, показатели и краткий отчет.
- [eda_overview.png](example_lite/eda_overview.png) и [intent_balance.png](example_lite/intent_balance.png) – обзор данных и распределение тем.
- [baseline_results.png](example_lite/baseline_results.png) и [transformer_results.png](example_lite/transformer_results.png) – графики для базовой модели и трансформера.
- [classification_silver.csv](example_lite/classification_silver.csv) и [ensemble_validation.csv](example_lite/ensemble_validation.csv) – результаты на авторазметке и подбор весов.
- [knowledge_base.json](example_lite/knowledge_base.json), [retrieval_control.csv](example_lite/retrieval_control.csv) и [retrieval_results.png](example_lite/retrieval_results.png) – статьи, проверка и график поиска.
- [draft_control.csv](example_lite/draft_control.csv) и [draft_audit.png](example_lite/draft_audit.png) – проверка черновиков и график результатов.
- [ood_control.csv](example_lite/ood_control.csv) и [scenario_predictions.csv](example_lite/scenario_predictions.csv) – посторонние вопросы и прогнозы по сценариям.

</details>

## Команда

| Участник | Вклад |
|---|---|
| Константин Ксенофонтов | Руководство, архитектура, маршрутизация, подготовка ответов, финальная доработка ноутбука, презентация и монтаж видео |
| Наталья Павлова | Очистка данных, восстановление диалогов и анализ их исходов |
| Сергей Тимакин | Исходный ноутбук, разбиение выборки и базовые классификаторы |
| Олеся Лисова | Объединение прототипов, классификация, NER, доработка поиска и ответов |
| Владислав Шитов | База знаний, настройка поиска и сверка выводов с кодом |

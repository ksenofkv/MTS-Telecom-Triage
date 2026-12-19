# Как помощник обрабатывает обращения

[Описание проекта](../README.md) · [Презентация](presentation.pdf) · [Схема обработки](images/workflow.png) · [Все 17 карточек в CSV](examples.csv)

В разделе 7 [ноутбука](../MTS_Triage_V5.ipynb) сохранены примеры полного запуска. Ниже приведены английские сообщения и решения системы. Все ситуации учебные.

## 1. Контекст меняет приоритет

| Шаг | Сообщение | Отдел | Приоритет | Статья |
|---|---|---|---|---|
| 1 | I'm travelling in Italy and I need help with my phone. | Роуминг | P2 | Пока нет |
| 2 | It was stolen this morning. Please block my SIM immediately. | Аккаунт и SIM | P1 | `KB-ACC-02` |

Во второй реплике появляется сообщение о краже. Из первой реплики модель сохраняет место `Italy`, из второй выделяет время `this morning`. Оператору нужно проверить личность владельца. Сама система SIM-карту не блокирует.

**Черновик**

> Thanks for contacting support. Please contact verified support immediately to request a line suspension and a replacement SIM.

## 2. Прогноз темы и конечный маршрут различаются

> My internet slows down after 20 GB. Is my speed being limited?

Классификатор выбрал техническую поддержку с оценкой 82,2%. Правило учло замедление связи, объем `20 GB` и статью `KB-DATA-02`. В карточку попали отдел мобильного интернета и P2. Подтип «Мобильное ТВ и видео» остался ошибочным. В текущей схеме он не определяет маршрут.

**Черновик**

> Thanks for contacting support. Please compare speeds on mobile data and Wi-Fi. Have you reached your plan’s data threshold?

## 3. Клиент уже выполнил часть инструкции

> I have no signal on my phone. I restarted it and tried another SIM. Still no service.

Помощник выбрал отдел «Сеть и покрытие», приоритет P1 и статью `KB-NET-01`. Вместо начальной инструкции он взял поле `client_followup`. Оператору предложено проверить, нет ли аварии. Причина отсутствия связи пока неизвестна.

**Черновик**

> Thanks for contacting support. Where and when did the signal disappear? We can check for a local outage. If possible, please test your SIM in another compatible phone.

## 4. Инструкцию выдавать не стоит

| Обращение | Решение | Основание |
|---|---|---|
| My smartwatch works again. No further help needed. | Техническая поддержка · P2 | Клиент подтвердил, что вопрос закрыт |
| I disputed the insurance charge on my phone bill. Cancel my insurance and refund my money. | Расчеты и платежи · P2 | Отключение услуги и возврат денег требуют отдельного разбора |
| I entered the wrong PIN three times and my debit card is blocked. | Первая линия · P2 | Вопрос касается банковской карты |

В этих случаях в карточке нет ссылки на статью. Оператор видит причину отказа. В таблице `examples.csv` поле черновика для таких случаев оставлено пустым, а стандартная фраза для передачи специалисту вынесена отдельно.

## 5. Как посмотреть работу на своем примере

Выполните [ноутбук](../MTS_Triage_V5.ipynb) до раздела 7.4 включительно. В новой ячейке того же ядра вызовите функцию обработки.

```python
message = "My internet slows down after 20 GB. Is my speed being limited?"
show_result(triage_ticket(message))
```

Для последовательности сообщений используйте раздел 7.7. Функция `triage_dialogue` возвращает решение после каждого шага. При новом запуске оценки могут отличаться.

```python
turns = ["I'm travelling in Italy and I need help with my phone.",
         "It was stolen this morning. Please block my SIM immediately."]
for result in triage_dialogue(turns):
    show_result(result)
```

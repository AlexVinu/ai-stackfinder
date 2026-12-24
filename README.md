# AI StackFinder

Локальный каталог и подбор стека по ролям для человека и ИИ-агента. Для поиска из исходников нужны Python 3.11+ и SQLite с FTS5. База строится в памяти при запуске. Сеть и обучение для поиска не нужны.

В рабочем снимке 17 001 карточка. В версии 1.0 их было 16 984. Стоимость и условия вручную проверены у пяти вариантов. Для трёх локальных вариантов подтверждено отсутствие платы за ПО в описанных условиях. Перед подбором проверяйте дату. Программа отправит вариант владельцу на пересмотр, когда пройдёт 180 дней.

[Формат и перенос базы](docs/format.ru.md) · [Результаты пилота](docs/pilot.ru.md) · [Границы доступа](docs/security.ru.md)

## Быстрый старт

Из корня репозитория выполните любую команду.

```sh
python3 -m ai_stackfinder search 'C#'
python3 -m ai_stackfinder search 'библиотека для создания MCP-сервера на Python'
python3 -m ai_stackfinder search 'прямая связь между устройствами' --kind library
python3 -m ai_stackfinder search 'база данных' --limit 3
python3 -m ai_stackfinder plan '{"хранение":"SQLite","поиск":"полнотекстовый поиск"}' --requirements '{"offline":true}'
python3 -m ai_stackfinder plan '{"облако":"Neon Launch"}'
```

Для длинных описаний попробуйте `search "embedded SQL database" --terms`. Первая команда находит C# с сохранением пунктуации. В третьем примере ожидаются SQLite и SQLite FTS5. В последнем роль остаётся открытой до решения владельца. Подбор ничего не устанавливает и не оплачивает.

### Как читать JSON

- `search` возвращает `results` и `suggestions`. Точное совпадение имени или псевдонима ограничивает выдачу этим именем. Иначе поиск ищет фразу через FTS5 с BM25 и [словарём RU/EN](ai_stackfinder/resources/synonyms.json). Если фраза из нескольких слов не найдена, поиск пробует отдельные слова. Флаги `--kind` и `--area` задают фильтры. [Типы, группировка и результаты проверки](docs/tasks.ru.md). Свой словарь можно передать через `--dictionary путь.json`. Для подсказок при пустой выдаче нужен флаг `--fuzzy` и дополнение `fuzzy`.
- `plan` принимает от 1 до 12 ролей. Значение роли — запрос или объект вида `{"query":"database","area":"data","kind":"library"}`. Поля `area` и `kind` необязательны. [Список рубрик](docs/taxonomy.ru.md).
- В `--requirements` доступны `offline` (логическое значение), `platform`, `license` (точное обозначение), `ram_mb` (сумма по уникальным вариантам) и `exclude` (массив ID). Неподдерживаемые поля вызывают ошибку.
- `selected` и `alternatives` содержат только допустимые варианты с подтверждённым статусом `free`. Для локальных карточек это отсутствие платы за ПО на имеющемся оборудовании. Затраты на инфраструктуру и сопровождение оцениваются отдельно. Проверяйте дату, условия и ограничения в `evidence`.
- В `owner_review` попадают платные, условные и неизвестные варианты, варианты с неизвестными обязательными параметрами и совпадения только по отдельным словам (`task_match_unverified`). `review_count` показывает их общее число. `--limit` от 1 до 50 ограничивает вывод, все найденные кандидаты проходят проверку. `rejections` считает причины отказов, `missing` объясняет пробелы.
- `complete` означает покрытие ролей. Проверяются явные конфликты. Совместимость разных компонентов остаётся `unverified` до испытаний. Если перебор остановился на 50 000 проверок, ответ содержит `search_limited: true`.

## Окружение и агент

```sh
uv sync --locked --extra importers --extra fuzzy --extra mcp
.venv/bin/ai-stackfinder search sqllite --fuzzy
.venv/bin/ai-stackfinder mcp
```

Последняя команда запускает сервер stdio до отключения клиента. В настройках клиента используйте абсолютный путь к исполняемому файлу и аргумент `mcp`. Доступны `search` по запросу или ролям, [`assess` по списку ID и `compare` для сравнения наборов](docs/assessment.ru.md), а также `plan` для сборки стека. [Проверка кандидатов и подсказки внешнего поиска](docs/discovery.ru.md). Клиент передаёт объекты JSON напрямую. Сервер читает только публичные карточки. Текст и ссылки в выдаче считайте внешними данными.

По умолчанию поиск лексический. Для гибридного режима передайте при запуске сервера `mcp --model /path/to/e5 --cache /path/to/vectors.sqlite`. В ответе `retrieval.mode` показывает фактический режим, `retrieval.fallback` — сбой модели. [Сравнение вариантов и настройка](docs/tasks.ru.md#гибридный-поиск).

## Личная база

Создайте файл `private/tools.yaml` с собственным постоянным ключом. Для локальной идеи внешняя ссылка необязательна.

```yaml
- id: private:local-search
  name: Мой поиск
  summary: Индекс заметок
  areas: [data]
  kind: cli
  mode: local
  offline: true
```

```sh
.venv/bin/ai-stackfinder add private/tools.yaml --personal private/me.sqlite
python3 -m ai_stackfinder search 'Мой поиск' --personal private/me.sqlite
python3 -m ai_stackfinder note verified:fts5 'Проверено в моей сборке' --kind test --personal private/me.sqlite
python3 -m ai_stackfinder export --personal private/me.sqlite
```

Команда `add` принимает список YAML или JSONL, требует дополнение `importers`. Повтор идентичной записи ничего не меняет. Конфликт по ID отменяет весь импорт. Заметки, решения и тесты хранятся отдельно, их можно увидеть в экспорте JSONL. Экспорт может содержать личные данные. Флаг `--with-notes` при поиске или подборе с `--personal` добавляет до 20 последних наблюдений по видимым ID. Для полной резервной копии используйте `python3 -m ai_stackfinder backup private/me.sqlite private/backup.sqlite`. Заметки не дают разрешения на расходы.

[Примеры подбора](docs/examples.ru.md) сохраняются локально командой `example` после проверки конкретной записи. Автоматического сбора нет.

## Разработка

```sh
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python -m pytest -q
uv build
```

Публичные снимки хранятся в [каталоге](ai_stackfinder/resources/catalog), [источники и условия](NOTICE.md) приведены отдельно. Для восстановления девяти импортированных снимков из исходных файлов с именами и хешами из [реестра](data/sources.lock.json) используйте `.venv/bin/python scripts/import_data.py data/raw`. Скрипт перезапишет производные снимки, тексты лицензий и учебные файлы. Скачивания нет. Для ручных карточек предназначен `verified.jsonl`. После подтверждённой смены внешнего ключа внесите пару «новый ключ → постоянный ID» в [identities.json](ai_stackfinder/resources/identities.json). Автоматического слияния похожих названий нет.

### Воспроизведение эксперимента на CPU

```sh
UV_PROJECT_ENVIRONMENT=.venv-train uv sync --locked --extra train --no-dev
.venv-train/bin/python scripts/train_torch.py --out runs/torch
.venv-train/bin/python scripts/train.py --out runs/numpy
diff runs/torch/benchmark.json runs/numpy/benchmark.json
```

Обучение использует снимки до 2017 года включительно. Эпоха выбирается на данных 2018 года. Проверка предсказывает добавления 2020 года по контексту 2019 года на 915 задачах. [Отчёт](ai_stackfinder/resources/model/benchmark.json) показывает MRR@10 0,115920 для совместного использования, 0,101234 для популярности и 0,096821 для нейросети. Интервал bootstrap 95% для разницы нейросети и косинусного сходства включает ноль. Рекомендации по истории остаются экспериментом.

[Дорожная карта](ROADMAP.md) · [Принципы](docs/design.ru.md) · [Стек](docs/stack.ru.md) · [Исследование](docs/research.ru.md)

[Обновление снимков, черновики и сверка источников](docs/updates.ru.md)

[Семантический поиск, разбор ТЗ и сравнение наборов](docs/planning.ru.md)

[Измерения и сравнение моделей выбора](docs/ranking.ru.md)

# Источники AI StackFinder

Лицензия MIT проекта относится к его собственному коду. У внешних данных и упоминаемых продуктов свои условия. Дата исходного снимка — 24 декабря 2026 года. Адреса и контрольные суммы входных файлов приведены в [реестре](data/sources.lock.json). Префикс ключа `source_key` указывает источник.

| Ключ | Источник и преобразование | Условия |
|---|---|---|
| `alt` | [AltStack, Aditya и участники](https://github.com/altstackHQ/altstack-data#license), выбраны описания, категории, ссылки и альтернативы | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) для данных |
| `cncf` | [Cloud Native Computing Foundation и участники](https://github.com/cncf/landscape#license), выбраны названия, категории и ссылки из landscape.yml, без логотипов и обогащения Crunchbase | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) для landscape.yml |
| `oss` | [OSS Tools Dataset](https://github.com/i-ayushsingh/oss-tools-dataset), метаданные проектов | [CC0](data/licenses/oss.txt) |
| `compose` | [Docker Awesome Compose](https://github.com/docker/awesome-compose), названия и ссылки на примеры | [CC0](data/licenses/compose.txt) |
| `dev` | [RitualDev-Lab, DevShelf](https://github.com/RitualDev-Lab/DevShelf), выдержки из каталога | [MIT](data/licenses/dev.txt) |
| `models` | [models.dev](https://models.dev/), сведения о моделях и провайдерах | [MIT](data/licenses/models.txt) |
| `lang` | [GitHub Linguist](https://github.com/github-linguist/linguist), названия языков, типы, расширения и псевдонимы | [MIT](data/licenses/lang.txt) |
| `alg` | [The Algorithms](https://github.com/TheAlgorithms/Python), указатель алгоритмов | [MIT](data/licenses/alg.txt) |
| `design` | [Java Design Patterns](https://github.com/iluwatar/java-design-patterns), названия модулей | [MIT](data/licenses/design.txt) |
| `jet` | [JetBrains Research](https://github.com/JetBrains-Research/similar-python-dependencies), история зависимостей, контрольные задачи, производные граф и модель | [MIT](data/licenses/jet.txt) |
| `verified` | Ручные карточки по [SQLite](https://sqlite.org/copyright.html), [FTS5](https://sqlite.org/fts5.html), [PostgreSQL](https://www.postgresql.org/about/licence/) и [Neon](https://neon.com/pricing) | Источник и границы оценки записаны в карточке |

У [17 дополнительных карточек](ai_stackfinder/resources/catalog/components.jsonl) источник описания указан в `url`, дата проверки — в `evidence.checked`. [Уточнения типов и поисковых меток](ai_stackfinder/resources/components.json) привязаны к ключам снимка и снабжены ссылками. Условия оплаты по новым описаниям не проверялись.

При импорте поля сокращены и нормализованы, добавлены идентификаторы и собственная классификация. В учебной выборке названия проектов заменены номерами. Авторы исходных материалов не участвуют в выборе стека.

Корпус выбора сжатия содержит производные численные замеры на публичных пакетах из uv.lock, без текстов пакетов. Сценарии созданы для эксперимента. Ответы Gemma содержат только ID вариантов и пропуски. [Методика](docs/ranking.ru.md).

# Переранжирование документов VK MARCO

Финальный проект курса «Информационный поиск и ранжирование» НИУ ВШЭ. Задача состоит в том, чтобы поднять релевантные документы среди заданных кандидатов для каждого запроса. Мой ник на Kaggle **Zybchenko Egor**. [Условие проекта](https://github.com/RuslanAllayarov/ir-course-hse-2026/tree/main/project)

CatBoostRanker с YetiRank объединяет **26 признаков** в итоговый скор. Это 24 текстовых признака, один логит BGE и покрытие запроса в нормализованном URL. BGE оценивает запрос вместе с заголовком и фрагментом документа, выбранным по BM25. Итоговый CatBoost содержит **514 деревьев**.

nDCG@10 итоговой модели на локальной валидации составила **0.665163**. Добавление URL-признака повысило nDCG@10 на Kaggle Public с 0.65689 до 0.65909.

Для локальной валидации выделено 2 908 запросов. При одинаковом количестве деревьев (395) добавление нормализованного URL-признака улучшило nDCG@10 на всех пяти фолдах. Средний прирост составил 0.001561, 95%-й доверительный интервал — [0.000976, 0.002223]. [Аналитический отчёт](report/README.md)

## Установка

Команды рассчитаны на PowerShell и Python 3.12.14. Запускайте их из корня проекта. Для расчёта BGE нужен NVIDIA GPU, а команда установки ниже использует PyTorch с CUDA 12.8.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\neural.py --check_gpu
```

По готовым кэшам CatBoost работает на CPU. Для этого достаточно создать окружение и установить `requirements.txt`.

Скачайте архив соревнования и распакуйте шесть файлов в `data/`. [Данные на Kaggle](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data)

```text
data/
├── vkmarco-docs.tsv
├── vkmarco-doctrain-queries.tsv
├── vkmarco-doctrain-qrels.tsv
├── vkmarco-doceval-queries.tsv
├── objects.csv
└── sample_submission.csv
```

Для расчёта логитов скачайте веса `BAAI/bge-reranker-v2-m3`. Скрипт использует ревизию `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` и сверяет SHA256 файлов. Ключ `--verify_only` проверяет уже скачанную модель.

```powershell
.\.venv\Scripts\python.exe .\download_model.py
```

## Предсказание и обучение

Из исходных данных `solution.py` рассчитывает признаки и запускает BGE для 63 546 тестовых пар. Сохранённая модель `artifacts/ranker.cbm` выставляет итоговые скоры. Результат записывается в `outputs/final_submission.csv` с колонками `ObjectId,Score`.

```powershell
.\.venv\Scripts\python.exe .\solution.py .\data
```

Если в `outputs/cache/` есть `text_features.npz`, `bge_scores.npz` и `url_features.npz`, укажите `--cached_only`. Эта команда использует сохранённые признаки и завершится ошибкой, если нужного кэша нет. Кэши привязаны к размеру и времени изменения исходных файлов в `data/`.

```powershell
.\.venv\Scripts\python.exe .\solution.py .\data --cached_only
if ($LASTEXITCODE -ne 0) { throw 'Prediction failed' }
$expected = (Get-Content -LiteralPath .\artifacts\final_config.json -Raw | ConvertFrom-Json).submitted_sha256
$actual = (Get-FileHash -LiteralPath .\outputs\final_submission.csv -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $expected) { throw 'Submission checksum differs' }
```

Для побайтового совпадения с отправленным CSV нужны исходные логиты BGE. При повторном расчёте FP16 значения могут немного отличаться.

`train.py` выбирает число деревьев на валидации и обучает новую модель на всех 460 030 размеченных парах. Результаты сохраняются в `outputs/retrained/`. Команда ниже требует кэши для обучающих и тестовых пар. Если кэшей нет, уберите `--cached_only`.

```powershell
.\.venv\Scripts\python.exe .\train.py .\data --threads 4 --cached_only
```

## Время и ресурсы

Корпус содержит 1 258 656 документов. Данные и веса BGE занимают около 19.1 ГБ на диске. Дополнительное место нужно для окружения и кэшей. Время этапов измерено на ноутбуке с RTX 5060 Laptop GPU и 15.61 GiB RAM.

| Этап | Время | Объём |
|---|---:|---|
| Текстовая подготовка и BM25F | 27 мин | Полный корпус |
| Расчёт логитов BGE | 3 ч 38 мин | 517 191 пара после пилота |
| Обучение CatBoost по кэшам | 7 мин | Выбор числа деревьев и обучение на всех размеченных парах |

Во время расчёта BGE пик памяти, занятой GPU-тензорами, составил 2.249 GiB. Время для одного только тестового набора отдельно не измерялось.

## Структура и проверки

| Путь | Содержимое |
|---|---|
| `solution.py`, `evaluate.py` | Построение признаков, сабмишн и метрика |
| `neural.py`, `url_features.py` | Выбор пассажа, BGE и URL-покрытие |
| `train.py`, `download_model.py` | Обучение CatBoost и загрузка закреплённых весов BGE |
| `artifacts/` | Модель CatBoost, параметры BGE и контрольные суммы |
| `report/` | Аналитический отчёт, графики и исходные таблицы |
| `research/` | Код дополнительных экспериментов и их тесты |
| `tests/` | Тесты итогового решения |

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -m unittest discover -s research -p 'test_*.py' -v
```

Для тестов достаточно окружения из `requirements.txt`. Они используют небольшие временные наборы.

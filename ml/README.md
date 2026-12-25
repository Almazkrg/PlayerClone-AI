# PlayerClone AI · ML Foundation

## Воспроизведение

Команды выполняются из корня репозитория в Python 3.12.9.

```bash
.venv/bin/python -m pip install -r requirements-ml.txt
.venv/bin/python -m ml.synthetic.generate --seed 42 --output data/synthetic
.venv/bin/python -m ml.preprocessing --input data/synthetic --output data/processed/synthetic --mode post_action --source synthetic --seed 42
.venv/bin/python -m unittest discover -s tests/ml -v
```

Для новой установки создайте virtual environment командой `python3.12 -m venv .venv`. Требуется NumPy для пространственного индекса трассы. Tests используют `unittest`. Повторный запуск с теми же файлами сравнивает результат побайтово. При изменении параметров укажите новый каталог вывода.

Для синтетического pre_action pilot используйте каталог с manifest.json и sessions/:

```bash
raw=data/local/dataset/pilot_pre_action
.venv/bin/python -m ml.preprocessing --input "$raw" --output data/local/phase2 --source synthetic --mode pre_action
.venv/bin/python -m ml.eda --raw "$raw" --processed data/local/phase2 --output data/local/eda --source synthetic --mode pre_action
.venv/bin/python -m ml.features --raw "$raw" --processed data/local/phase2 --source synthetic --mode pre_action
```

В feature_quality_report.json поле previous_command_baseline содержит точность повтора записанных предыдущих команд для каждого split.

## Данные и alignment

Generator создаёт 24 независимые sessions по 600 samples с шагом 0,05 s. В каждой имитируется один заезд с нулевой стартовой скоростью. Команда удерживается три physics frames по 1/60 s. Источник, формат, seed и перечень sessions записаны в `manifest.json`. Идентификаторы игроков начинаются с `synthetic_player_`. Поле `source` сохраняется в обработанной таблице и обоих JSON. Эти данные предназначены для проверки pipeline.

| Режим | Raw CSV | Пара |
|---|---|---|
| `post_action` | Исторические 17 полей logger. Допускается добавленный в конце `episode_id` либо `episode_id,telemetry_format`. | Observation строки t, команда следующей валидной смежной строки t+1. |
| `pre_action` | 30 полей из game.data_logger.TELEMETRY_FIELDS. Также поддерживается ранний формат из 19 полей. В каждой строке ожидается `pre_action`. | Все observation, включая ускорение, измерены до применения записанной команды. Observation и targets взяты из одной строки. |

В обоих режимах `timestamp` — время от начала session. Режим передаётся явно. Loader проверяет header, маркеры формата и имеющийся manifest. Для synthetic dataset manifest обязателен. Для legacy CSV из 17 полей источник и момент измерения декларирует вызывающая сторона.

Для реальных заездов используйте `--input data/sessions --source real --output data/processed/real`. Один CSV соответствует одной session. Идентификаторы и порядок строк сохраняются. Loader исключает повреждённые строки и начинает новый сегмент после них. Повторные timestamps и возврат времени относительно последней принятой строки приводят к исключению строки. Новые сегменты также начинаются при смене episode или трассы, временном разрыве более 0,15 s (параметр `--max-gap`) и физически неправдоподобном скачке позиции. Без явного `episode_id` reset рядом со стартовой позицией иногда неразличим.

## Выход preprocessing

- `aligned.csv` содержит разрешённые observation от `position_x` до `track_curvature`, два targets и столбцы происхождения. `source_file`, `observation_line` и `target_line` указывают исходные строки. Для будущего обучения список входов задаёт `OBSERVATIONS` в `schema.py`.
- `quality_report.json` содержит число прочитанных и принятых строк, ошибки с именем файла и номером строки, границы сегментов с причинами и число сформированных пар. Конфликт контракта или manifest останавливает всю обработку до публикации результата.
- `splits.json` фиксирует назначение целых sessions и seed. Внутри игрока применяется группировка по набору трасс, если каждая группа содержит минимум три пригодные sessions. Иначе используются все sessions игрока одной группой. В каждой группе validation и test получают по одной пятой sessions с округлением вниз, минимум по одной. Остальные идут в train. Если у игрока меньше трёх пригодных sessions, его пары помечаются `unassigned`.

## Phase 3 · Exploratory Data Analysis

Для обработанного synthetic dataset из Phase 2 выполните из корня репозитория:

```bash
.venv/bin/python -m ml.eda --raw data/synthetic --processed data/processed/synthetic --output reports/eda/synthetic --source synthetic --mode post_action
.venv/bin/python -m unittest discover -s tests/ml -v
```

Для human telemetry передайте `--raw data/sessions --processed data/processed/real --output reports/eda/real --source real` и фактический `--mode`. Сначала выполните preprocessing с теми же источником и режимом. Mode `pre_action` требует маркеров формата и episode из контракта Phase 2. Префикс `synthetic_player_` используется генератором и зарезервирован для synthetic данных.

EDA читает `quality_report.json`, `splits.json` и `aligned.csv`, проверяет их согласованность с raw CSV и использует существующие назначения sessions. Для поведенческого отчёта нужна хотя бы одна train-пара. Входные файлы остаются доступными только для чтения со стороны pipeline.

- `eda_summary.json` содержит dataset-wide покрытие, частоту записи, причины исключений из Phase 2, descriptive statistics по train, частоты записанных команд и отдельно частоты aligned targets.
- `player_statistics.csv` и `track_statistics.csv` содержат поведенческие метрики только по train. В `session_statistics.csv` покрытие, длительность и частота есть для всех валидных sessions. Поведенческие колонки заполнены только у train sessions.
- `eda_report.md` объясняет определения, знаменатели и измеренные различия. Порог для анализа поворотов вычисляется по train. При отсутствии подходящих строк значение средней скорости в поворотах остаётся пустым.
- PNG с префиксами 01 и 02 показывают покрытие всех splits. Графики 03–13 используют только train. В заголовке и PNG metadata указаны источник и выборка. Единицы скорости — px/s, положение использует экранную ось Y, направленную вниз.

Повторный запуск с теми же входами и параметрами проверяет файлы результата побайтово. Для новой версии данных укажите отдельный `--output`. Для headless-выполнения используется backend Agg. Если системный font cache недоступен для записи, можно указать временный каталог через `MPLCONFIGDIR`.

## Phase 4 · Feature Engineering

Из корня репозитория выполните:

```bash
.venv/bin/python -m ml.features --raw data/synthetic --processed data/processed/synthetic --source synthetic --mode post_action
.venv/bin/python -m unittest discover -s tests/ml -v
```

Для real telemetry передайте `--raw data/sessions --processed data/processed/real --source real` и режим logger. CLI проверяет соответствие raw данных, split manifest и aligned pairs. Выходные таблицы и feature dictionary находятся в `data/processed/features/<source>/<mode>/`, диагностический JSON и Markdown — в `reports/features/<source>/<mode>/`.

Behaviour-вектор описывает одну завершённую комбинацию player × session × track. Объединение строк группы использует валидные samples. Все характеристики скорости рассчитаны по модулю, стандартное отклонение использует N−1. Неопределённые значения сохраняются пустыми. Полные формулы, единицы и роли полей приведены в feature_dictionary.json. Screening использует только train sessions. Для кластеризации читать колонки из списка recommended в quality report. Median imputation и scaling на данном этапе не применяются.

Для cloning используйте ключи cloning.inputs из словаря. Targets и metadata имеют отдельные списки. В post_action строка состояния t содержит результат уже применённой команды t и предсказывает t+1; в pre_action для прогноза t доступна команда t−1. На inference вызывайте CausalExtractor.step с observation, ключом (session_id, segment_id) и последней применённой командой. Передавайте None при отсутствии истории. Для нового эпизода нужен новый ключ сегмента. Опция `--rolling-window 5` добавляет средние модуля скорости и front sensor по последним пяти доступным observations в пределах сегмента. Такие артефакты получают суффикс `-rolling-5`.

## Phases 5–8 · Synthetic session clustering and profiles

Run `.venv/bin/python -m ml.clustering` after the pre_action steps above. The CLI checks the Phase 4 behaviour table against the Phase 2 split manifest. The default artifact directory is `data/processed/clustering/synthetic/pre_action/`. The seed is 42. Inputs are the Phase 4 allowlisted behaviour fields. Train medians impute missing values, the Phase 4 screen removes unusable and redundant fields, and StandardScaler fits the retained training columns.

K-Means evaluates k=2…5 with 20 starts. Validation silhouette selects k, with training silhouette and smaller k as tie-breakers. The diagonal GMM evaluates 1…5 components with five starts and a 0.1 variance floor added in scaled units. Validation mean log likelihood selects among converged candidates, with training BIC then smaller k breaking ties. Counts are capped by the available training sessions and distinct vectors. Undefined validation silhouettes rank last. The two PCA axes (one at rank one) are for display. Session assignments, posterior columns and PCA coordinates share a CSV keyed by session ID. PCA loadings are unit principal-axis coefficients.

Load a trusted local models.joblib with joblib.load and pass it with a behaviour DataFrame to `ml.clustering.models.predict`. Load profiles.json with json.load and call `ml.clustering.profiles.lookup(profiles, player_id)`. Returned fields follow the persisted order. Each profile averages that player's imputed training features in original units. Unseen players get the training-session population mean. Profiles are independent of clustering model selection. For future evaluation on training sessions themselves, construct out-of-fold profiles to exclude the session being scored.

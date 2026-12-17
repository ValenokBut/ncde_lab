# NCDE Lab

Обучение Neural CDE, выбор новых наблюдений, чувствительность к геометрии пути и проверки устойчивости. Весь проект запускается через `python main.py`. Команды независимы, поэтому проверка таблиц, active и атаки на готовые модели не запускают обучение.

Готовые команды для запуска всех экспериментов с нуля находятся в [commands/README.md](commands/README.md).

Исходные 12 обученных моделей для второго active и исследования чувствительностей находятся в `weights/frozen/`. Команды из `commands/` используют их по умолчанию. Чтобы обучить модели заново, укажите пустую папку через `NCDE_RUNS`.

## Быстрый старт

Из корня распакованного проекта, Python 3.12. Проверено на Linux с CPU. Для Windows вместо `source .venv/bin/activate` используйте `.venv\Scripts\Activate.ps1` в PowerShell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --help
python main.py verify
python -m pytest -q
```

`requirements.txt` фиксирует версии основных библиотек проверки. Целостность исходных данных, весов и таблиц можно проверить командой `sha256sum --check reference/SHA256SUMS`. Для установки как пакета с командой `ncde` доступен `python -m pip install -e ".[dev,magnet]"`. При работе на GPU установите сборку PyTorch, совместимую с вашей CUDA. У команд с моделью есть выбор `--device auto`, `cpu` или `cuda`.

### Что можно запустить сразу

```bash
python main.py paired --input reference/active/per_sample_auc.csv
python main.py slopes --input reference/sensitivity/intervals.csv
python main.py tightness --input reference/coverage --out outputs/tightness
python main.py theory --only T1 T2 T3b T3c
python main.py verify --replay 500
```

| Команда | Что получится |
|---|---|
| `verify` | `outputs/verification.csv` с результатами по ячейкам десяти таблиц. `missing` означает отсутствие измерений, `rounding` означает совпадение после промежуточного округления. `--require-all` требует прямого совпадения всех ячеек. |
| `paired` | `outputs/paired.csv` с разностями AUC и 95%-ми интервалами по траекториям. По умолчанию 10 000 выборок, seed 20261211. Для своей пары добавьте `--pair joint_multiclass longest`. |
| `slopes` | Средние по траекториям наклоны логарифмов чувствительности, нормы градиента, нормы скобок и множителей разложения. |
| `tightness` | `real_tightness_summary.csv` с покрытием, отношением стандартного отклонения ошибок к средней ширине интервала и bootstrap-интервалами. |
| `theory` | `outputs/theory/witnesses.csv` и `rates.csv`. Описание численного примера приведено ниже. |
| `verify --replay 500` | Дополнительно пересчитывает на CPU 500 ответов до атаки для каждой из трёх моделей с сохранённым аудитом. Для быстрой проверки достаточно `--replay 2`. |

## Обучение и веса

`data/CharacterTrajectories.zip` уже включён. Используется разделение UCI MATLAB с seed 20261105. В нём 966 обучающих, 171 валидационная, 285 калибровочных и 1 436 тестовых записей. Это отдельное стратифицированное разбиение. Нормализация обучается на тренировочных данных.

```bash
python main.py train --train-mode mixed --interp cubic --seed 0 --train-only --checkpoint-root runs
```

`dense` использует полные записи. `mixed` в каждую эпоху выбирает полную запись или 5, 8, 13, 17 нерегулярных наблюдений. `linear` и `cubic` задают линейную интерполяцию и натуральный кубический сплайн. Валидация выбирает лучшие веса. Флаг `--train-only` пропускает итоговое тестирование.

```bash
python main.py train-grid --seeds 0 --checkpoint-root runs-grid
python main.py train-grid --seeds 0,1,2 --checkpoint-root runs-paper
```

Первая команда обучает четыре модели. Вторая обучает все 12 конфигураций исследования чувствительности. Каждая команда — самостоятельный вариант запуска. Списки режимов, интерполяторов и сидов разделяются запятыми. Справку по параметрам обучения открывает `python main.py train --help`.

Стандартный путь весов — `runs/mixed/cubic/seed_0/best.pt`. Рядом сохраняются `config.json`, `last.pt` и `history.csv`. Папку `runs` можно заменить через `--checkpoint-root`. Для отдельной модели `train --out DIR` указывает конечную папку, а `active`, `coverage` и `diagnostics` принимают `--checkpoint DIR/best.pt` с соседним `config.json`. При изменении настроек выбирайте новую папку вывода. Завершённые запуски можно повторно использовать.

Чтобы использовать сохранённые исходные веса в примерах с `--checkpoint-root`, замените `runs` на `weights/frozen`. Каждая папка содержит `best.pt`, конфигурацию, историю обучения и сохранённые тестовые результаты.

## Active

### Первый эксперимент

```bash
python main.py active-first --checkpoint-from weights/first --no-train --out outputs/first
```

Пять равномерных точек, до 16 запросов, основная метрика KL-AUC относительно предсказания по полной записи. Исторический seed здесь 20261105. Для короткой проверки добавьте `--test-limit 2 --budgets 0 1 --solver-check-examples 1` и укажите новый `--out`.

### Второй эксперимент

После обучения одной Mixed Cubic можно запустить сравнение на 500 объектах.

```bash
python main.py active --checkpoint runs/mixed/cubic/seed_0/best.pt \
  --modes mixed --interps cubic --seeds 0 --samples 500 --extra 8 \
  --policies joint_multiclass joint_multiclass_global longest max_area \
  --out outputs/mixed-cubic
python main.py paired --input outputs/mixed-cubic/per_sample_auc.csv --out outputs/mixed-cubic/paired.csv
```

Для таблицы из отчёта нужны четыре модели с seed 0. Пропустите `--policies`, чтобы включить все 17 методов.

```bash
python main.py active --protocol frozen --checkpoint-root runs-grid --seeds 0 --plot
python main.py paired
python main.py verify --active-dir outputs/active-frozen
```

Начальные точки — первый, средний и последний отсчёты. У каждой политики свой набор открытых точек. Для расчёта NLL-AUC используются бюджеты от 0 до 8. Сводка пишется в `summary_auc.csv`, результаты по объектам в `per_sample_auc.csv`, выбранные индексы в `decisions.csv` каждой модели.

| Обозначение | Как выбирается следующий промежуток |
|---|---|
| `joint_multiclass` | Max‑R для нескольких классов с локальными ограничениями скорости. После запроса дочерние промежутки наследуют исходный предел. |
| `joint_multiclass_global` | Тот же критерий с общей оценкой скорости по обучающей выборке. |
| `joint_fixed`, `joint_current` | Пара классов фиксируется в начале или обновляется после запроса. |
| `longest`, `max_area`, `max_sensitivity` | Максимальная длительность, допустимая площадь или чувствительность. |
| `hermite_direct`, `hermite_area_c`, `lie4_c` | Оценки по интерполяции Эрмита и скобкам Ли. |

`--alpha 0.05` задаёт уровень ошибки при калибровке локальной скорости. Если открытые точки несовместимы с оценкой, метод выбирает самый длинный доступный промежуток и записывает это событие. `--protocol dido` и `--protocol sequential` воспроизводят два ранних протокола с собственными списками методов. `--eval-only --out DIR` пересобирает сводку из завершённых запусков.

## Hotspots и чувствительность

```bash
python main.py hotspots --checkpoint-root runs-paper --samples 48
python main.py summarize --analysis analysis --checkpoint-root runs-paper
python main.py time --analysis analysis
python main.py sensitivity --checkpoint-root runs-paper --target-pair shared
python main.py slopes --input mechanism/shared/intervals.csv
```

`hotspots` измеряет изменение разности двух логитов при противоположных изгибах пути на одном промежутке. `time` считает ранговые корреляции со временем и длиной. `sensitivity` раскладывает чувствительность на норму градиента, норму скобок и их согласованность. В режиме `shared` пару классов задаёт Dense Linear того же сида. При наличии только одной модели используйте `--target-pair own` и путь `mechanism/own/intervals.csv`. Для короткой проверки добавьте `--seeds 0 --samples 2` к `hotspots` и `sensitivity`.

## Скорость, ускорение и покрытие

```bash
python main.py coverage --checkpoint-root runs --seeds 0 --nobs 9,17 --samples 80 --calibrate-output
python main.py tightness --input outputs/coverage --out outputs/tightness-new
python main.py diagnostics --checkpoint-root runs --seed 0 --samples 40 --nobs 9,17,33,65
```

`coverage` сравнивает разность логитов на полной записи и ломаной по редким точкам для Mixed Cubic. При `--calibrate-output` первые 100 калибровочных записей используются для скорости, следующие 60 — для поправки на выходе. `--skip-probes` отключает проверку дополнительных путей. `diagnostics` оценивает скорость и ускорение на одних объектах. Для всех пар выбранных оценок передайте `--combine-all`.

```bash
python main.py diagnostics --checkpoint-root runs --seed 0 --nobs 17 \
  --L-methods local_fit,local_95,global_train \
  --M-methods accel_fit,accel_cal95,global_train_max \
  --combine-all --out outputs/lm-grid
```

| Оценка | Скорость $L$ | Ускорение $M$ |
|---|---|---|
| По наблюдаемым точкам | `secant` | — |
| Регрессия по обучающим записям | `local_fit` | `accel_fit` |
| С калибровкой 90%, 95%, 99% | `local_90`, `local_95`, `local_99` | `accel_cal90`, `accel_cal95`, `accel_cal99` |
| Общая по обучающим записям | `global_train` | `global_train_max` |
| Общая с калибровкой 95% | `global_cal_95` | `global_cal95` |
| По полной тестовой записи | `oracle_dense` | `oracle_dense` |

`oracle_dense` предназначен только для диагностики. Наблюдаемые скорость и ускорение здесь вычисляются по конечным разностям. Калибровка 99% требует как минимум 99 независимых калибровочных записей. Для объединения ограничений берётся меньшая из двух верхних оценок вклада **на каждом промежутке**, затем вклады суммируются.

## Аугментации и устойчивость

В исходном опыте $\rho$ задаёт предел амплитуды при обучении. Предел $\varepsilon$ используется при последующей атаке. Для одной новой модели достаточно следующих команд.

```bash
python main.py augment --arch original --arm bracket --rho 0.25 --seed 0 \
  --active-limit 0 --checkpoint-root runs-augmented
python main.py epsilon --checkpoint-root runs-augmented --seeds 0 \
  --archs original --arms bracket --rhos 0.25 --samples 500
python main.py compare --checkpoint-root runs-augmented --expected-seeds 1
```

В таблице отчёта используются `original` и `no_endpoint`, методы `baseline`, `random`, `bracket` и значения $\rho$ 0,25 и 1,25. Команда `epsilon` без фильтров обрабатывает найденные модели с seed 0. Укажите `--dry-run` для просмотра списка. До атаки проверяются метрики исходного чекпоинта.

Для отдельного опыта с дообучением Mixed Cubic есть четыре чекпоинта в `weights/robust`. Чтобы заново получить отсутствующий аудит `bracket_direct`, выполните

```bash
python main.py robust evaluate --branch bracket_direct \
  --checkpoint weights/robust/bracket_direct/best.pt --eval-samples 500 \
  --cert-iterations 8 --out outputs/robust
```

Для проверки команды на двух записях используйте `--eval-samples 2 --eps-grid 0,0.2 --random-attacks 1 --pgd-steps 1 --pgd-restarts 1 --cert-iterations 0` и отдельный `--out`. Для нового дообучения используйте `python main.py robust train --branch bracket_select5 --checkpoint-root runs`. `robust summarize` объединяет результаты. Эмпирическая точность после поиска атак, интервальная проверка RK4 и достаточное условие для непрерывной модели выводятся отдельно.

## MagNet

Материалы T37 и N87 поставляются отдельно. В `--prepared DIR` нужны подкаталоги `T37` и `N87`. Для каждого материала `MAT` в его подкаталоге должны быть `MAT_heldout_test.npz`, `MAT_calibration.npz` и `split_manifest.json`. Вместо `--prepared` можно передать `--data-dir DIR` с `scalar-full.parquet` и `part-*.parquet` для обоих материалов.

```bash
python main.py magnet --suite grid --prepared data/magnet --l-modes per_grid fixed_global --out outputs/magnet-grid
python main.py magnet --suite lie --prepared data/magnet --out outputs/magnet-lie
python main.py verify --magnet-summary outputs/magnet-grid/summary.csv
```

`grid` запускает восемь методов отчёта. `lie` добавляет ещё четыре. В `per_grid` скорость калибруется для каждой сетки, в `fixed_global` используется общий предел. Для короткого прогона добавьте `--max-test 2 --workers 1`. Для проверки готового `summary.csv` файлы NPZ не требуются.

## Численные примеры

`theory` решает $dz_1=dx,\ dz_2=\sin(z_1)\,dy$ с выходом $\tanh(z_2)$ для двух путей с одинаковыми наблюдениями и противоположными изгибами. T1 и T2 измеряют остаток после учёта площади, T3b и T3c — половину разности выходов при ограничениях скорости и ускорения. На сетках по умолчанию наклоны по числу промежутков близки к $-2,-2,-1,-2$. Это дополнительная иллюстрация на конкретной системе и фиксированных сетках. Минимаксная оптимальность требует аналитического доказательства.

## Где менять код

| Файл или пакет | Назначение |
|---|---|
| `main.py`, `ncde/cli.py` | Выбор команды и загрузка нужного модуля |
| `ncde/model.py`, `ncde/checkpoints.py` | Архитектура, интегратор RK4 и загрузка весов |
| `ncde/data.py`, `ncde/paths.py`, `ncde/brackets.py` | Разбиения, интерполяция, изгибы и скобки |
| `ncde/active/methods.py`, `ncde/active/statistics.py` | Правила выбора точки и парные сравнения |
| `ncde/bounds/speed.py`, `ncde/bounds/acceleration.py` | Оценки $L$ и $M$ |
| `ncde/bounds/dido.py`, `ncde/bounds/support.py` | Геометрия Дидоны и совместный радиус |
| `ncde/analysis/`, `ncde/robustness/`, `ncde/magnet/` | Анализ промежутков, атаки и эксперименты MagNet |
| `reference/`, `weights/`, `data/` | Сохранённые результаты, 12 исходных моделей и другие доступные веса, данные |

Архив содержит пользовательские данные и веса для локального воспроизведения. Перед публичной публикацией проверьте условия их распространения. Исходные ZIP и текст отчёта в пакет не дублируются. Локальные результаты запусков исключены из Git через `.gitignore`.

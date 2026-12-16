# Отчёт по практике - Physical AI (PandaPickCube)

---

## Урок 1. Зачем симуляторы

Разобрана роль симулятора (безопасность, воспроизводимость,
стоимость), состав симуляции (сцена, робот, объекты, физический движок),
сравнение MuJoCo / Isaac Sim / Gazebo / PyBullet / Drake / Genesis, понятие
sim-to-real gap.

MuJoCo выбран как компромисс "точные контакты + быстрый запуск +
CPU-совместимость"; фотореализм и промышленный стек остаются за Isaac Sim.

---

## Урок 2. Установка и подготовка среды

Проверены два образа (`environment/Dockerfile`,
`environment/Dockerfile.cpu`), скрипты `scripts/run_container.sh` и
`kill_container.sh`, цепочка VNC (Xvfb -> x11vnc -> websockify/noVNC).

**Команды.**

```bash
./scripts/run_container.sh            # автовыбор GPU/CPU
python3 scripts/check_env.py          # версии, устройства, reset/step
python3 scripts/grab_screenshot.py    # PNG сцены без X-сервера
```

**Артефакты.** `artifacts/env_report.txt`, `artifacts/scene.png`; скриншот
рабочего стола - `scripts/grab_screenshot.py --vnc` внутри контейнера либо
вручную из браузера (noVNC).

---

## Урок 3. Структура проекта

Разобрана связка `config.py` -> `train.py` -> `inference.py`,
роль `device_utils.py` (выбор CUDA/MPS/CPU и перевод MJX на бэкенд `jax`
без GPU), работа тестов.

Написаны `tests/test_env.py` (загрузка среды, `reset`, `step`),
`tests/test_train.py` (конфиг PPO), плюс добавленный
`tests/test_cfg_overrides.py` (переопределение конфига для уроков 7-8).

---

## Урок 4. Запуск обучения

**Команды.**

```bash
python3 train.py --num_envs 4096 --max_iters 1024 --save_interval 50 --exp_name my_first_run
python3 train.py --num_envs 64   --max_iters 300  --exp_name my_first_run   # CPU
```

**Артефакты.** `logs/my_first_run/config.json`, `model_50.pt … model_1000.pt`,
`events.out.tfevents.*`, `train_summary.json` (время обучения, применённые
переопределения - нужно для таблиц уроков 7-8).

---

## Урок 5. Инференс, видео, сравнение чекпоинтов

**Команды.**

```bash
python3 inference.py --checkpoint logs/my_first_run/model_1000.pt --episodes 5
python3 inference.py --checkpoint logs/my_first_run/model_1000.pt \
                     --record logs/my_first_run/video.mp4 --episodes 3
python3 scripts/compare_checkpoints.py --experiment logs/my_first_run \
--checkpoints 50,500,last --episodes 5
```

**Артефакты.** `logs/my_first_run/video.mp4`, `artifacts/video_iter50.mp4`,
`artifacts/video_iter500.mp4`, сводка `artifacts/CHECKPOINTS.md`
(чекпоинт -> SR -> средняя награда -> видео).

---

## Урок 6. Робастность и OOD

Меняем один параметр, остальные фиксируем; метрика - успехов из 10. 
Baseline (in-domain) -> лестница сдвига куба -> лестница шума наблюдений.
Остановка, когда SR падает примерно вдвое.

```bash
python3 scripts/run_experiments.py --checkpoint logs/my_first_run/model_1000.pt --episodes 10
```

**Артефакты.** `artifacts/RESULTS.md` (таблица), `artifacts/results.json`,
`artifacts/exp1_indomain.mp4`, `artifacts/exp2_far.mp4`, `artifacts/exp3_noise.mp4`,
логи каждого прогона `artifacts/eval_*.log`.


| Эксперимент | Параметры | SR | Захваты | Средняя награда |
|---|---|---|---|---|
| Эксп. 1 (in-domain) | позиция куба из обучения | 10/10 | 10/10 | 1424.01 |
| Эксп. 2 (сдвиг куба) | cube_x=0.06, cube_y=0.04 | 0/10 | 0/10 | 266.31 |
| Эксп. 3 (шум) | obs_noise=0.02 | 4/10 | 7/10 | 809.66 |

1. Порог по сдвигу куба наступает раньше, чем по шуму: политика обучена на
   узком распределении позиций, а шум датчиков частично гасится сглаживанием
   действий.
2. Generalization gap - падение SR между in-domain и OOD; sim-to-real gap -
   дополнительное падение на реальном железе.
3. Исправляется доменной рандомизацией: случайные позиции куба, масса и трение,
   задержки и шум сенсоров при обучении.
4. Менять два параметра одновременно нельзя - результат не удастся отнести
   к конкретному фактору.

---

## Урок 7. Параметры обучения и веса награды

В `train.py` добавлены `--reward_scale`, `--set` и
`--learning_rate`; переопределение идёт внутри `env_cfg.unlocked()` до
`registry.load`, значение приводится к типу поля (`cfg_overrides.py`,
покрыт тестами).

```bash
python3 scripts/run_param_experiments.py --train_iters 501 --episodes 5
```

Скрипт ставит 5 опытов, меняя ровно один параметр относительно baseline:
`num_envs` вдвое меньше, `max_iters` вдвое меньше, `box_target=40`,
`robot_target_qpos=30`. Каждый обучается в свою папку `logs/<exp_name>/`,
затем измеряется SR и средняя награда, а время берётся из `train_summary.json`.

**Артефакты.** `artifacts/PARAMS.md`, `artifacts/param_results.json`,
`artifacts/train_*.log`.

| Опыт | Что изменено | SR | Захваты | Средняя награда | Время обучения, с |
|---|---|---|---|---|---|
| `baseline` | - | 1/10 | 10/10 | 1210.48 | 2463 |
| `num_envs_2048` | num_envs: 64 -> 2048 | 0/10 | 0/10 | 699.01 | 1314 |
| `max_iters_250` | max_iters: 501 -> 250 | 0/10 | 0/10 | 730.95 | 1222 |
| `box_target_strong` | вес награды box_target: 1.0 -> 40.0 | 0/10 | 0/10 | 517.21 | 2342 |
| `qpos_strong` | вес награды robot_target_qpos: 1.0 -> 30.0 | 0/10 | 0/10 | 106.99 | 2077 |



---

## Урок 8. Самостоятельный эксперимент

Гипотеза формулируется до запуска -> меняется один параметр ->
обучение -> замер SR -> сравнение с baseline -> вывод.

```bash
python3 scripts/run_final_experiment.py --name my_hypothesis \
  --hypothesis "Снижение learning_rate до 5e-4 повысит SR за счёт стабильности PPO" \
  --change "--learning_rate 5e-4" --episodes 10
```

**Артефакт.** `artifacts/FINAL.md` - гипотеза, команда, результат, вердикт
(подтвердилась / опровергнута / значимых изменений нет) с дельтой к baseline.
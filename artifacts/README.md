# Артефакты прогона

| Файл | Появляется после | Урок |
|---|---|---|
| `env_report.txt` | `scripts/check_env.py` | 2 |
| `scene.png` | `scripts/grab_screenshot.py` | 2 |
| `CHECKPOINTS.md`, `video_iter*.mp4` | `scripts/compare_checkpoints.py` | 5 |
| `RESULTS.md`, `results.json`, `exp1_indomain.mp4`, `exp2_far.mp4`, `exp3_noise.mp4` | `scripts/run_experiments.py` | 6 |
| `PARAMS.md`, `param_results.json`, `train_*.log` | `scripts/run_param_experiments.py` | 7 |
| `FINAL.md` | `scripts/run_final_experiment.py` | 8 |

Чекпоинты и `video.mp4` лежат рядом с логами: `logs/<exp_name>/`.

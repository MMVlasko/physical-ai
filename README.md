# Physical AI – Практика

Репозиторий закрывает все уроки практикума: от Docker и структуры проекта до
самостоятельного эксперимента с гипотезой. Среда - `PandaPickCube`
(MuJoCo Playground), обучение - PPO (RSL-RL), инференс - PyTorch-политика.

## Запуск

```bash
pip install -r requirements-lock.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # или /cu124

python3 scripts/check_env.py                  # урок 2
bash scripts/run_all.sh                       # уроки 2–8 подряд
```

Через Docker:

```bash
./scripts/run_container.sh            # автоопределение GPU/CPU
./scripts/run_container.sh --cpu
```

Внутри контейнера рабочий каталог `/workspace`, вход - <http://localhost:6080/vnc.html>.
Результаты - [REPORT.md](REPORT.md).

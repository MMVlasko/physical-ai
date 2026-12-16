#!/usr/bin/env bash
# Полный цикл практики: уроки 2–8.
#   bash scripts/run_all.sh      
#   PROFILE=cpu bash scripts/run_all.sh
#   PROFILE=gpu bash scripts/run_all.sh
# Переопределяемо: NUM_ENVS, ITERS, EPISODES, EXP_NAME, RUN_FINAL=1
set -uo pipefail
cd "$(dirname "$0")/.."

PROFILE="${PROFILE:-auto}"
if [ "$PROFILE" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    PROFILE=gpu
  else
    PROFILE=cpu
  fi
fi

if [ "$PROFILE" = "gpu" ]; then
  NUM_ENVS="${NUM_ENVS:-4096}"; ITERS="${ITERS:-1000}"; EPISODES="${EPISODES:-10}"
else
  NUM_ENVS="${NUM_ENVS:-64}";   ITERS="${ITERS:-300}";  EPISODES="${EPISODES:-5}"
fi
EXP_NAME="${EXP_NAME:-my_first_run}"

mkdir -p logs artifacts
echo "== Профиль: ${PROFILE} | сред: ${NUM_ENVS} | итераций: ${ITERS}"

echo; echo "== Урок 2. Проверка установки"
python3 scripts/check_env.py | tee artifacts/env_report.txt
python3 scripts/grab_screenshot.py --out artifacts/scene.png || echo "рендер недоступен, пропускаю"

echo; echo "== Урок 3. Тесты"
python3 -m pytest tests/ -q 2>&1
TEST_RC=${PIPESTATUS[0]}

echo; echo "== Урок 4. Обучение"
python3 train.py --num_envs "${NUM_ENVS}" --max_iters "${ITERS}" \
  --save_interval 50 --exp_name "${EXP_NAME}" 2>&1 | tee artifacts/train.log

CKPT="$(ls -1 logs/${EXP_NAME}/model_*.pt 2>/dev/null \
  | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)"
if [ -z "${CKPT}" ]; then
  echo "!! чекпоинтов нет - обучение не дошло до сохранения"; exit 1
fi
echo "== Финальный чекпоинт: ${CKPT}"

echo; echo "== Урок 5. Инференс, видео, сравнение чекпоинтов"
python3 inference.py --checkpoint "${CKPT}" --episodes "${EPISODES}"
python3 inference.py --checkpoint "${CKPT}" --episodes 3 \
  --record "logs/${EXP_NAME}/video.mp4" || echo "видео не записалось"
python3 scripts/compare_checkpoints.py --experiment "logs/${EXP_NAME}" \
  --checkpoints "50,last" --episodes "${EPISODES}"

echo; echo "== Урок 6. Робастность: сдвиг куба и шум"
python3 scripts/run_experiments.py --checkpoint "${CKPT}" --episodes "${EPISODES}"

echo; echo "== Урок 7. Параметры обучения и веса награды"
python3 scripts/run_param_experiments.py --train_iters "${ITERS}" \
  --episodes "${EPISODES}" --num_envs "${NUM_ENVS}"

if [ "${RUN_FINAL:-0}" = "1" ]; then
  echo; echo "== Урок 8. Самостоятельный эксперимент"
  python3 scripts/run_final_experiment.py --name my_hypothesis \
    --hypothesis "Снижение learning_rate до 5e-4 повысит SR за счёт стабильности PPO" \
    --change "--learning_rate 5e-4" --max_iters "${ITERS}" --episodes "${EPISODES}"
fi

echo; echo "==================== ИТОГ ===================="
echo "чекпоинт:        ${CKPT}"
echo "тесты:           $( [ "$TEST_RC" -eq 0 ] && echo PASSED || echo FAILED )"
for f in artifacts/env_report.txt artifacts/scene.png artifacts/CHECKPOINTS.md \
         artifacts/RESULTS.md artifacts/PARAMS.md artifacts/FINAL.md \
         logs/${EXP_NAME}/video.mp4; do
  [ -e "$f" ] && echo "готово:          $f"
done
echo "TensorBoard:     tensorboard --logdir logs/ --bind_all"

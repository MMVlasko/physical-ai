PROFILE ?= cpu
EXP     ?= my_first_run
CKPT    ?= $(shell ls -1 logs/$(EXP)/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)

.PHONY: help env test train video lesson5 lesson6 lesson7 lesson8 all clean

help:
	@echo "make env       - проверка установки (урок 2)"
	@echo "make test      - pytest (урок 3)"
	@echo "make train     - обучение logs/$(EXP) (урок 4)"
	@echo "make video     - инференс и video.mp4 (урок 5)"
	@echo "make lesson5   - сравнение чекпоинтов (урок 5)"
	@echo "make lesson6   - сдвиг куба и шум (урок 6)"
	@echo "make lesson7   - параметры обучения и награды (урок 7)"
	@echo "make lesson8   - свой эксперимент с гипотезой (урок 8)"
	@echo "make all       - всё подряд"

env:
	python3 scripts/check_env.py

test:
	python3 -m pytest tests/ -q

train:
	python3 train.py --exp_name $(EXP)

video:
	python3 inference.py --checkpoint $(CKPT) --episodes 5
	python3 inference.py --checkpoint $(CKPT) --episodes 3 --record logs/$(EXP)/video.mp4

lesson5:
	python3 scripts/compare_checkpoints.py --experiment logs/$(EXP) --checkpoints 50,last

lesson6:
	python3 scripts/run_experiments.py --checkpoint $(CKPT)

lesson7:
	python3 scripts/run_param_experiments.py

lesson8:
	python3 scripts/run_final_experiment.py --name my_hypothesis \
	  --hypothesis "Гипотеза: <впишите до запуска>" --change "--learning_rate 5e-4"

all:
	bash scripts/run_all.sh

clean:
	rm -rf artifacts/*.mp4 artifacts/*.log artifacts/*.json artifacts/*.md logs/__pycache__
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +

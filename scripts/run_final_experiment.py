"""Урок 8: самостоятельный эксперимент с гипотезой.

Цикл: гипотеза -> изменение одного параметра -> обучение -> замер SR ->
сравнение с baseline -> вывод в artifacts/FINAL.md.

Пример:
    python3 scripts/run_final_experiment.py \
        --name my_hypothesis \
        --hypothesis "Снижение learning_rate до 5e-4 повысит SR, потому что обучение станет стабильнее" \
        --change "--learning_rate 5e-4" --episodes 10
"""
import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def last_checkpoint(exp_name):
    files = glob.glob(os.path.join(REPO, "logs", exp_name, "model_*.pt"))
    if not files:
        return None
    return max(files, key=lambda p: int(re.search(r"model_(\d+)", p).group(1)))


def evaluate(ckpt, episodes):
    cmd = [sys.executable, os.path.join(REPO, "scripts", "eval_policy.py"),
           "--checkpoint", ckpt, "--episodes", str(episodes)]
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    out = proc.stdout + proc.stderr
    for ln in out.splitlines():
        if ln.startswith("RESULT_JSON "):
            return json.loads(ln[len("RESULT_JSON "):])
    print(out[-3000:])
    raise RuntimeError("оценка не удалась")


def baseline_sr(explicit):
    if explicit is not None:
        return explicit
    path = os.path.join(REPO, "artifacts", "param_results.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("baseline_sr")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="имя эксперимента")
    ap.add_argument("--hypothesis", required=True, help="формулировка гипотезы")
    ap.add_argument("--change", action="append", default=[],
                    help='флаги train.py одной строкой, например "--reward_scale box_target=10"')
    ap.add_argument("--max_iters", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--baseline_sr", type=float, default=None,
                    help="SR baseline (по умолчанию берётся из param_results.json)")
    args = ap.parse_args()

    extra = []
    for chunk in args.change:
        extra += shlex.split(chunk)

    cmd = [sys.executable, "train.py", "--exp_name", args.name,
           "--max_iters", str(args.max_iters)] + extra
    print("\n$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    with open(os.path.join(REPO, "artifacts", f"train_{args.name}.log"), "w",
              encoding="utf-8") as f:
        f.write(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        print((proc.stdout + proc.stderr)[-3000:])
        raise SystemExit("обучение упало")

    ckpt = last_checkpoint(args.name)
    if ckpt is None:
        raise SystemExit("чекпоинт не найден")
    s = evaluate(ckpt, args.episodes)

    base = baseline_sr(args.baseline_sr)
    if base is None:
        verdict = "baseline неизвестен - запустите scripts/run_param_experiments.py"
        delta = ""
    else:
        diff = s["success_rate"] - base
        delta = f"{diff:+.0%}"
        if diff > 0.05:
            verdict = "гипотеза подтвердилась"
        elif diff < -0.05:
            verdict = "гипотеза опровергнута"
        else:
            verdict = "значимых изменений нет"

    md = ["", f"## {args.name}", "",
          f"**Гипотеза.** {args.hypothesis}", "",
          f"**Изменение.** `{' '.join(extra) if extra else '-'}`", "",
          f"**Команда.** `python3 train.py --exp_name {args.name} "
          f"--max_iters {args.max_iters} {' '.join(extra)}`", "",
          f"**Результат.** SR {s['successes']}/{s['episodes']}, "
          f"средняя награда {s['mean_reward']:.2f}"
          + (f", baseline {base:.0%}, Δ {delta}" if base is not None else ""), "",
          f"**Вывод.** {verdict.capitalize()}.", "",
          f"_Записано: {datetime.now():%Y-%m-%d %H:%M}_", ""]

    path = os.path.join(REPO, "artifacts", "FINAL.md")
    header = ("# Самостоятельный эксперимент (урок 8)\n"
              if not os.path.exists(path) else "")
    with open(path, "a", encoding="utf-8") as f:
        f.write(header + "\n".join(md))
    print(f"\nГотово: {path}")
    print(f"SR: {s['successes']}/{s['episodes']} | {verdict}")


if __name__ == "__main__":
    main()

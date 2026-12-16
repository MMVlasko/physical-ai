"""Урок 7: изменение параметров обучения и веса компоненты награды.

Каждый опыт меняет РОВНО ОДИН параметр относительно baseline, затем
обучается в свою папку logs/<exp_name>/ и измеряется на инференсе
(success rate + средняя награда). Результат: artifacts/PARAMS.md и
artifacts/param_results.json.

Пример:
    python3 scripts/run_param_experiments.py --train_iters 300 --episodes 10
    python3 scripts/run_param_experiments.py --only baseline,box_target_strong
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (имя опыта, что меняем, доп. флаги для train.py)
def experiments(num_envs, iters):
    scale_envs = max(8, num_envs // 2)
    scale_iters = max(50, iters // 2)
    return [
        ("baseline", "-", []),
        (f"num_envs_{scale_envs}",
         f"num_envs: {num_envs} -> {scale_envs}",
         ["--num_envs", str(scale_envs)]),
        (f"max_iters_{scale_iters}",
         f"max_iters: {iters} -> {scale_iters}",
         ["--max_iters", str(scale_iters)]),
        ("box_target_strong",
         "вес награды box_target: 1.0 -> 40.0",
         ["--reward_scale", "box_target=40"]),
        ("qpos_strong",
         "вес награды robot_target_qpos: 1.0 -> 30.0",
         ["--reward_scale", "robot_target_qpos=30"]),
    ]


def last_checkpoint(exp_name):
    files = glob.glob(os.path.join(REPO, "logs", exp_name, "model_*.pt"))
    if not files:
        return None
    return max(files, key=lambda p: int(re.search(r"model_(\d+)", p).group(1)))


def train(exp_name, extra, iters, num_envs=None, log_path=None):
    cmd = [sys.executable, "train.py", "--exp_name", exp_name,
           "--max_iters", str(iters)]
    if num_envs is not None:
        cmd += ["--num_envs", str(num_envs)]
    cmd += extra
    print("\n$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    wall = time.time() - t0
    out = proc.stdout + proc.stderr
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(out)
    if proc.returncode != 0:
        print(out[-3000:])
        raise RuntimeError(f"обучение {exp_name} упало (rc={proc.returncode})")
    return wall


def evaluate(ckpt, episodes, tag):
    cmd = [sys.executable, os.path.join(REPO, "scripts", "eval_policy.py"),
           "--checkpoint", ckpt, "--episodes", str(episodes)]
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    out = proc.stdout + proc.stderr
    with open(os.path.join(REPO, "artifacts", f"eval_{tag}.log"), "w",
              encoding="utf-8") as f:
        f.write(out)
    for ln in out.splitlines():
        if ln.startswith("RESULT_JSON "):
            return json.loads(ln[len("RESULT_JSON "):])
    print(out[-3000:])
    raise RuntimeError(f"оценка {tag} не удалась")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_iters", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--num_envs", type=int, default=None,
                    help="среды для baseline (по умолчанию выбирает train.py)")
    ap.add_argument("--only", default=None,
                    help="список опытов через запятую (по умолчанию все)")
    args = ap.parse_args()
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from device_utils import default_num_envs
    num_envs = args.num_envs or default_num_envs()
    os.makedirs(os.path.join(REPO, "artifacts"), exist_ok=True)

    planned = experiments(num_envs, args.train_iters)
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        planned = [e for e in planned if e[0] in wanted]

    rows = []
    for exp_name, change, extra in planned:
        print("=" * 62)
        print(f"  Опыт: {exp_name} ({change})")
        print("=" * 62)
        wall = train(exp_name, extra, args.train_iters,
                     log_path=os.path.join(REPO, "artifacts",
                                           f"train_{exp_name}.log"))
        ckpt = last_checkpoint(exp_name)
        if ckpt is None:
            print(f"  нет чекпоинтов для {exp_name}, пропускаю")
            continue
        s = evaluate(ckpt, args.episodes, f"param_{exp_name}")

        summary_path = os.path.join(REPO, "logs", exp_name, "train_summary.json")
        train_seconds = wall
        if os.path.exists(summary_path):
            with open(summary_path, encoding="utf-8") as f:
                train_seconds = json.load(f).get("train_seconds", wall)

        rows.append({"exp_name": exp_name, "change": change,
                     "checkpoint": os.path.relpath(ckpt, REPO),
                     "episodes": s["episodes"], "successes": s["successes"],
                     "sr": s["success_rate"], "mean_reward": s["mean_reward"],
                     "train_seconds": round(train_seconds, 1)})

    base = next((r for r in rows if r["exp_name"] == "baseline"), None)
    base_sr = base["sr"] if base else None

    md = ["# Изменение параметров обучения и награды (урок 7)", "",
          f"Baseline: {args.train_iters} итераций, {num_envs} сред, "
          f"эпизодов на точку: {args.episodes}.", "",
          "| Опыт | Что изменено | SR | Средняя награда | Время обучения, с |",
          "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| `{r['exp_name']}` | {r['change']} | "
                  f"{r['successes']}/{r['episodes']} | {r['mean_reward']:.2f} | "
                  f"{r['train_seconds']:.0f} |")

    with open(os.path.join(REPO, "artifacts", "PARAMS.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(REPO, "artifacts", "param_results.json"), "w",
              encoding="utf-8") as f:
        json.dump({"train_iters": args.train_iters, "num_envs": num_envs,
                   "baseline_sr": base_sr, "rows": rows},
                  f, ensure_ascii=False, indent=2)
    print("\nГотово: artifacts/PARAMS.md, artifacts/param_results.json")


if __name__ == "__main__":
    main()

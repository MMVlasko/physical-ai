"""Урок 5: сравнение чекпоинтов - видео и success rate для раннего,
промежуточного и финального чекпоинтов.

Пример:
    python3 scripts/compare_checkpoints.py --experiment logs/my_first_run \
        --checkpoints 50,500,last --episodes 5
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def checkpoints_in(exp_dir):
    found = {}
    for path in glob.glob(os.path.join(exp_dir, "model_*.pt")):
        m = re.search(r"model_(\d+)\.pt$", path)
        if m:
            found[int(m.group(1))] = path
    return found


def resolve_spec(spec, available):
    """'50' -> 50, 'last' -> максимальная итерация, 'model_50.pt' -> 50."""
    spec = spec.strip()
    if spec in ("last", "final", ""):
        return max(available)
    m = re.search(r"(\d+)", spec)
    if not m:
        raise ValueError(f"не понял чекпоинт: {spec!r}")
    it = int(m.group(1))
    if it not in available:
        raise SystemExit(f"нет model_{it}.pt; доступны: {sorted(available)}")
    return it


def run_eval(ckpt, episodes, record=None, seed=42):
    cmd = [sys.executable, os.path.join(REPO, "scripts", "eval_policy.py"),
           "--checkpoint", ckpt, "--episodes", str(episodes), "--seed", str(seed)]
    if record:
        cmd += ["--record", record]
    print("\n$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    out = proc.stdout + proc.stderr
    for ln in out.splitlines():
        if ln.startswith("RESULT_JSON "):
            return json.loads(ln[len("RESULT_JSON "):])
    print(out[-3000:])
    raise RuntimeError("оценка не удалась: " + " ".join(cmd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="logs/my_first_run")
    ap.add_argument("--checkpoints", default="50,500,last")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--out_dir", default="artifacts")
    args = ap.parse_args()

    exp_dir = args.experiment if os.path.isabs(args.experiment) \
        else os.path.join(REPO, args.experiment)
    available = checkpoints_in(exp_dir)
    if not available:
        raise SystemExit(f"в {exp_dir} нет чекпоинтов model_*.pt - сначала обучите модель")

    iters = [resolve_spec(s, available) for s in args.checkpoints.split(",")]
    os.makedirs(os.path.join(REPO, args.out_dir), exist_ok=True)

    rows = []
    for it in sorted(set(iters)):
        video = os.path.join(args.out_dir, f"video_iter{it}.mp4")
        summary = run_eval(available[it], args.episodes, record=video)
        rows.append((it, summary, video))

    md = ["# Сравнение чекпоинтов (урок 5)", "",
          f"Эксперимент: `{os.path.relpath(exp_dir, REPO)}`, "
          f"эпизодов на чекпоинт: {args.episodes}", "",
          "| Чекпоинт | SR | Захваты | Средняя награда | Видео |",
          "|---|---|---|---|---|"]
    for it, s, video in rows:
        md.append(f"| model_{it}.pt | {s['successes']}/{s['episodes']} "
                  f"| {s['grasps']}/{s['episodes']} | {s['mean_reward']:.2f} "
                  f"| `{os.path.relpath(video, REPO)}` |")

    out = os.path.join(REPO, args.out_dir, "CHECKPOINTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\nГотово:", out)


if __name__ == "__main__":
    main()

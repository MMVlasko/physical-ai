"""Урок 6: робастность политики к сдвигу куба и шуму наблюдений.

Схема: baseline (in-domain), затем лестница сдвигов куба и лестница шума.
Останавливаемся, когда success rate падает примерно вдвое относительно
baseline - это и есть искомый порог. Результат: artifacts/RESULTS.md,
artifacts/results.json и три видео exp{1,2,3}_*.mp4.
"""
import argparse
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAR_LADDER = [(0.06, 0.04), (0.10, 0.07), (0.15, 0.10), (0.20, 0.13), (0.25, 0.16)]
NOISE_LADDER = [0.02, 0.05, 0.10, 0.20, 0.30]


def run_eval(ckpt, episodes, cube_x=None, cube_y=None, noise=0.0,
             record=None, seed=42, tag="eval"):
    cmd = [sys.executable, os.path.join(REPO, "scripts", "eval_policy.py"),
           "--checkpoint", ckpt, "--episodes", str(episodes), "--seed", str(seed)]
    if cube_x is not None:
        cmd += ["--cube_x", str(cube_x)]
    if cube_y is not None:
        cmd += ["--cube_y", str(cube_y)]
    if noise:
        cmd += ["--obs_noise", str(noise)]
    if record:
        cmd += ["--record", record]
    print("\n$ " + " ".join(cmd), flush=True)

    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    out = proc.stdout + proc.stderr
    os.makedirs(os.path.join(REPO, "artifacts"), exist_ok=True)
    with open(os.path.join(REPO, "artifacts", f"eval_{tag}.log"), "w",
              encoding="utf-8") as f:
        f.write(out)

    for ln in out.splitlines():
        if ln.startswith("RESULT_JSON "):
            return json.loads(ln[len("RESULT_JSON "):])
    print(out[-3000:])
    raise RuntimeError("оценка не удалась: " + " ".join(cmd))


def row(name, params_text, s):
    return {"name": name, "params": params_text, "episodes": s["episodes"],
            "successes": s["successes"], "grasps": s["grasps"],
            "sr": s["success_rate"], "mean_reward": s["mean_reward"]}


def to_markdown(rows, base_sr):
    out = ["| Эксперимент | Параметры | SR | Захваты | Средняя награда |",
           "|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['name']} | {r['params']} | "
                   f"{r['successes']}/{r['episodes']} | "
                   f"{r['grasps']}/{r['episodes']} | {r['mean_reward']:.2f} |")
    out += ["", f"Baseline (in-domain): **{base_sr:.0%}**. "
                f"Порог «половина baseline»: **{base_sr / 2:.0%}**."]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--video_episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    art = os.path.join(REPO, "artifacts")
    os.makedirs(art, exist_ok=True)
    ckpt = os.path.abspath(args.checkpoint)
    rows = []

    print("=" * 62)
    print("  Эксперимент 1 - in-domain (позиция куба из обучения)")
    print("=" * 62)
    base = run_eval(ckpt, args.episodes, tag="exp1_baseline")
    rows.append(row("Эксп. 1 (in-domain)", "позиция куба из обучения", base))
    run_eval(ckpt, args.video_episodes,
             record=os.path.join(art, "exp1_indomain.mp4"), tag="exp1_video")
    base_sr = base["success_rate"]

    if base_sr == 0:
        print("\nBaseline не решает задачу: сдвиг куба и шум пока не показательны.")
        print("Сначала доведите обучение, затем повторите эксперимент.")
    else:
        target = base_sr / 2

        print("=" * 62)
        print("  Эксперимент 2 - сдвиг куба (out-of-distribution)")
        print("=" * 62)
        chosen = None
        for cx, cy in FAR_LADDER:
            s = run_eval(ckpt, args.episodes, cube_x=cx, cube_y=cy,
                         tag=f"far_{cx}_{cy}")
            rows.append(row("Эксп. 2 (сдвиг куба)", f"cube_x={cx}, cube_y={cy}", s))
            if s["success_rate"] <= target:
                chosen = (cx, cy)
                break
        cx, cy = chosen or FAR_LADDER[-1]
        run_eval(ckpt, args.video_episodes, cube_x=cx, cube_y=cy,
                 record=os.path.join(art, "exp2_far.mp4"), tag="exp2_video")

        print("=" * 62)
        print("  Эксперимент 3 - шум наблюдений")
        print("=" * 62)
        chosen_n = None
        for nz in NOISE_LADDER:
            s = run_eval(ckpt, args.episodes, noise=nz, tag=f"noise_{nz}")
            rows.append(row("Эксп. 3 (шум)", f"obs_noise={nz}", s))
            if s["success_rate"] <= target:
                chosen_n = nz
                break
        nz = chosen_n if chosen_n is not None else NOISE_LADDER[-1]
        run_eval(ckpt, args.video_episodes, noise=nz,
                 record=os.path.join(art, "exp3_noise.mp4"), tag="exp3_video")

    with open(os.path.join(art, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": ckpt, "episodes": args.episodes,
                   "baseline_sr": base_sr, "rows": rows},
                  f, ensure_ascii=False, indent=2)

    md = ["# Результаты экспериментов (урок 6)", "",
          f"Чекпоинт: `{os.path.relpath(ckpt, REPO)}`, "
          f"эпизодов на точку: {args.episodes}", "",
          to_markdown(rows, base_sr), "", "## Видео", "",
          "- `artifacts/exp1_indomain.mp4` - штатный режим;",
          "- `artifacts/exp2_far.mp4` - сдвинутый куб;",
          "- `artifacts/exp3_noise.mp4` - зашумлённые наблюдения.", ""]
    with open(os.path.join(art, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\nГотово: artifacts/RESULTS.md, artifacts/results.json, artifacts/*.mp4")


if __name__ == "__main__":
    main()

"""Проверка установки (урок 2): версии, устройства, работоспособность среды."""
import os
import platform
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Путь для сохранения отчёта
REPORT_DIR = "artifacts"
REPORT_FILE = os.path.join(REPORT_DIR, "env_report.txt")


def line(k, v, f=None):
    """Вывести строку в консоль и (опционально) в файл."""
    s = f"{k:<32} {v}"
    print(s)
    if f is not None:
        f.write(s + "\n")


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        import importlib.metadata as md

        def header(title):
            s = "=" * 62
            print(s)
            f.write(s + "\n")
            print(f"  {title}")
            f.write(f"  {title}\n")
            print(s)
            f.write(s + "\n")

        def separator():
            s = "-" * 62
            print(s)
            f.write(s + "\n")

        header("Проверка окружения Physical AI (PandaPickCube)")
        line("Python", sys.version.split()[0], f)
        line("Платформа", platform.platform(), f)
        line("MUJOCO_GL", os.environ.get("MUJOCO_GL", "<не задан>"), f)
        line("TMPDIR", os.environ.get("TMPDIR", "<по умолчанию>"), f)
        _, _, free = shutil.disk_usage("/")
        line("Свободно на /", f"{free / 2**30:.1f} GiB", f)
        line("nvidia-smi", "есть" if shutil.which("nvidia-smi") else "нет", f)
        separator()

        for pkg in ["mujoco", "mujoco-mjx", "playground", "rsl-rl-lib", "jax",
                    "jaxlib", "numpy", "torch", "imageio", "tensorboard"]:
            try:
                line(pkg, md.version(pkg), f)
            except md.PackageNotFoundError:
                line(pkg, "не установлен", f)
        separator()

        import torch
        line("torch.cuda.is_available()", torch.cuda.is_available(), f)
        try:
            import jax
            line("jax.devices()", str(jax.devices()), f)
        except Exception as e:
            msg = f"JAX не импортируется: {e}"
            print(msg)
            f.write(msg + "\n")
        separator()

        t0 = time.time()
        import jax
        import numpy as np
        from mujoco_playground import registry
        from device_utils import apply_mjx_overrides_to_playground_cfg
        from config import ENV_NAME

        cfg = registry.get_default_config(ENV_NAME)
        apply_mjx_overrides_to_playground_cfg(cfg)
        env = registry.load(ENV_NAME, config=cfg)
        line("Среда " + ENV_NAME,
             f"observation_size={env.observation_size}, "
             f"action_size={env.action_size}, "
             f"episode_length={cfg.episode_length}", f)
        state = jax.jit(env.reset)(jax.random.PRNGKey(0))
        state = jax.jit(env.step)(state, np.zeros(env.action_size, dtype=np.float32))
        line("reset/step", f"OK, reward={float(state.reward):.4f} "
                           f"({time.time() - t0:.1f} с)", f)

        print(msg)
        f.write(msg + "\n")

    print(f"\nОтчёт сохранён в: {REPORT_FILE}")


if __name__ == "__main__":
    main()
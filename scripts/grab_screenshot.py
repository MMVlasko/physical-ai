"""Артефакт урока 2: изображение сцены PandaPickCube.

Без X-сервера рендерит кадр через env.render (EGL/OSMesa) в PNG - это
подтверждает, что симулятор работает. Для скриншота рабочего стола VNC
запускайте с --vnc внутри контейнера, где поднят Xvfb (:99).
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/scene.png")
    ap.add_argument("--vnc", action="store_true",
                    help="снять скриншот X-дисплея (нужен scrot/import)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    if args.vnc:
        for tool, cmd in (
            ("scrot", ["scrot", "-o", args.out]),
            ("import", ["import", "-window", "root", args.out]),
        ):
            if subprocess.call(["which", tool], stdout=subprocess.DEVNULL) == 0:
                rc = subprocess.call(cmd, env=os.environ.copy())
                print(f"{tool}: rc={rc} -> {args.out}")
                return
        print("Нет scrot/import. Установите imagemagick или снимите скриншот "
              "в браузере (noVNC) и сохраните как", args.out)
        return

    import numpy as np
    import jax
    from mujoco_playground import registry
    from device_utils import apply_mjx_overrides_to_playground_cfg
    from config import ENV_NAME

    cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(cfg)
    env = registry.load(ENV_NAME, config=cfg)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    frames = env.render([state], height=480, width=640)

    import imageio.v3 as iio
    iio.imwrite(args.out, np.asarray(frames[0]))
    print(f"Сцена сохранена: {args.out}")


if __name__ == "__main__":
    main()

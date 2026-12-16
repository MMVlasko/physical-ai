"""Переопределение параметров конфигурации среды (уроки 7–8).

Позволяет менять вложенные поля конфига Playground по «точечному» пути,
например ``reward_config.scales.box_target=40`` или
``reward_config.scales.robot_target_qpos=30``, не редактируя исходники
библиотеки. Значение приводится к типу текущего поля, поэтому
``box_target=40`` и ``box_target=40.0`` дают одинаковый результат.
"""

from __future__ import annotations

from typing import Any, Iterable, Tuple

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def coerce_like(current: Any, raw: str) -> Any:
    """Приводит строку к типу текущего значения поля."""
    if isinstance(current, bool):
        low = raw.strip().lower()
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
        raise ValueError(f"не булево значение: {raw!r}")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(float(raw))
    if isinstance(current, float):
        return float(raw)
    if current is None:
        # тип неизвестен - угадываем: число, иначе строка
        try:
            return float(raw) if ("." in raw or "e" in raw.lower()) else int(raw)
        except ValueError:
            return raw
    return raw


def resolve(cfg: Any, dotted: str) -> Tuple[Any, str]:
    """Возвращает (родительский объект, имя последнего звена) для пути."""
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part] if isinstance(node, dict) else getattr(node, part)
    return node, parts[-1]


def apply_override(cfg: Any, dotted: str, raw: str) -> Tuple[Any, Any]:
    """Ставит cfg.<dotted> = raw. Возвращает (было, стало)."""
    parent, leaf = resolve(cfg, dotted)
    if isinstance(parent, dict):
        old = parent.get(leaf)
        parent[leaf] = coerce_like(old, raw)
        return old, parent[leaf]
    old = getattr(parent, leaf)
    setattr(parent, leaf, coerce_like(old, raw))
    return old, getattr(parent, leaf)


def parse_assignments(pairs: Iterable[str], prefix: str = "") -> list:
    """['box_target=40', ...] -> [('reward_config.scales.box_target', '40'), ...]."""
    out = []
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"ожидался формат key=value, получено: {item!r}")
        key, _, value = item.partition("=")
        out.append((f"{prefix}{key.strip()}", value.strip()))
    return out

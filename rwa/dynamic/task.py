"""Phase durations for grasp, carry, insertion, release, retreat, and the later joint reset.

Grasp and the cabled transfer default to configuration estimates. Insertion timing can cite a
MuJoCo trace. Release and retreat on the recorded pin success are the task policy constants:
that trace ends at success and does not open the gripper or leave the socket.
The joint reset is arm occupancy for the next washer. It is not part of the work window.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ORDER = ("grasp", "transfer", "sync_align", "insert", "release", "retreat", "reset")
WORK = ORDER[:-1]
LABELS = {
    "grasp": "抓取",
    "transfer": "带线转运",
    "sync_align": "同步对准",
    "insert": "插入",
    "release": "松爪",
    "retreat": "安全退离",
    "reset": "关节复位",
}
REASONS = {
    "lower_window": "抓取无法在下层窗口内完成",
    "upper_window": "上层窗口在该阶段结束前关闭",
    "transfer_misses_insert_window": "带线转运之后赶不上插入窗口",
    "emergency_stop_abort": "急停：中止推进并撤离，不计入新的作业时间",
    "arm_occupied": "机械臂尚未空闲",
    "continuous_ik": "边界处连续逆解未通过",
    "joint_speed": "关节速度超出模型限值",
    "cable_length": "抓取到插入的线长余量不足",
    "no_interval": "预测范围内没有可用启动时刻",
    "missing_pairing": "缺少上下线配对依据",
    "missing_phase_offset": "同步线缺少相位偏移",
    "missing_explicit_pair": "独立驱动缺少配对编号或上层位置",
}


def load_phase_file(path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return json.loads(path.read_text())


def phases_from_excerpt(excerpt: dict) -> list[dict]:
    """Build the ordered phase list. Durations for cited states are differences of the trace."""
    by_state = {}
    previous = None
    rows = []
    for item in excerpt["transitions"]:
        if previous is not None:
            by_state.setdefault(previous["to"], []).append(item["time_s"] - previous["time_s"])
        previous = item
        rows.append(item)
    if rows:
        by_state.setdefault(rows[-1]["to"], [])
    catalog = {}
    for name, spec in excerpt["phases"].items():
        if spec.get("states"):
            duration = sum(sum(by_state.get(state, [])) for state in spec["states"])
        else:
            duration = float(spec["duration_s"])
        catalog[name] = dict(spec, duration_s=round(duration, 6), name=name, label=LABELS[name])
    for name, spec in excerpt.get("estimates", {}).items():
        catalog[name] = dict(spec, duration_s=float(spec["duration_s"]), name=name, label=LABELS[name])
    missing = [name for name in ORDER if name not in catalog]
    if missing:
        raise ValueError(f"Phase excerpt is missing {missing}")
    return [catalog[name] for name in ORDER]


def coerce_phases(raw) -> list[dict]:
    if isinstance(raw, list):
        by_name = {item["name"]: item for item in raw}
    elif isinstance(raw, dict) and "transitions" in raw:
        return phases_from_excerpt(raw)
    elif isinstance(raw, dict):
        by_name = raw
    else:
        raise ValueError("phases must be a list or a name map")
    phases = []
    for name in ORDER:
        spec = by_name.get(name)
        if spec is None:
            raise ValueError(f"Missing phase {name}")
        duration = float(spec["duration_s"])
        if duration < 0:
            raise ValueError(f"{name} duration must be non-negative")
        phases.append({
            "name": name,
            "label": LABELS[name],
            "duration_s": duration,
            "source": spec.get("source", "config_estimate"),
            "citation": spec.get("citation") or spec.get("note"),
            "counts_as": spec.get("counts_as", "arm_occupancy" if name == "reset" else "work"),
        })
    return phases


def work_duration(phases: list[dict]) -> float:
    return sum(phase["duration_s"] for phase in phases if phase["name"] in WORK)


def evidence(phases: list[dict]) -> dict:
    """Say which durations were estimated, which a MuJoCo trace measured, and which are policy constants."""
    groups = {"config_estimate": [], "mujoco_run": [], "mujoco_policy": []}
    for phase in phases:
        groups.setdefault(phase["source"], []).append(phase["name"])
    return {
        "config_estimate": groups.get("config_estimate", []),
        "mujoco_run": groups.get("mujoco_run", []),
        "mujoco_policy": groups.get("mujoco_policy", []),
        "note": (
            "抓取和带线转运是配置估算。同步对准和插入时长来自已有 MuJoCo 成功记录。"
            "该记录在 success 结束，没有松爪和退离采样；这两段使用 MuJoCo 任务策略里的固定时长。"
            "关节复位只计入机械臂占用。"
        ),
    }

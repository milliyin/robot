from typing import Dict, NamedTuple, Tuple


Vector3 = Tuple[float, float, float]
JointPoseDeg = Dict[str, float]


class ToolPoseMeasurementCm(NamedTuple):
    sim_xyz: Vector3
    real_xyz: Vector3


JOINT_POSES_DEG: Dict[str, JointPoseDeg] = {
    "home": {"s1": 0.0, "s2": 0.0, "s3": 0.0, "s4": 0.0, "s5": 0.0},
    "pose_a": {"s1": 20.0, "s2": 20.0, "s3": 30.0, "s4": 0.0, "s5": 0.0},
    "pose_b": {"s1": -20.0, "s2": 30.0, "s3": 40.0, "s4": 10.0, "s5": 20.0},
    "pose_c": {"s1": 95.0, "s2": -53.713004, "s3": 70.206658, "s4": 86.573269, "s5": 0.0},
    "t0": {"s1": 1.941486, "s2": -57.0, "s3": 132.725653, "s4": 7.994506, "s5": 0.0},
    "t1": {"s1": -34.066183, "s2": 38.234047, "s3": 90.873353, "s4": 0.0, "s5": 90.0},
    "t2": {"s1": -36.066, "s2": 44.234, "s3": 76.873, "s4": -35.0, "s5": 96.0},
    "t3": {"s1": -36.066, "s2": 44.234, "s3": 76.873, "s4": -35.0, "s5": 96.0},
    "t4": {"s1": 1.941486, "s2": -57.0, "s3": 132.725653, "s4": 7.994506, "s5": 100.0},
    "t5": {"s1": 31.941, "s2": -35.0, "s3": 132.726, "s4": -35.0, "s5": 100.0},
    "t5_4": {"s1": 41.941, "s2": -57.0, "s3": 126.726, "s4": -28.0, "s5": 100.0},
    "t5_5": {"s1": 31.941, "s2": 1.0, "s3": 88.626, "s4": -35.0, "s5": 100.0},
    "t6": {"s1": 35.941, "s2": 39.0, "s3": 68.726, "s4": -35.0, "s5": 100.0},
    "t7": {"s1": 35.941, "s2": 39.0, "s3": 68.726, "s4": -35.0, "s5": 100.0},
}

MEASURED_TOOL_POSES_CM: Dict[str, ToolPoseMeasurementCm] = {
    "home": ToolPoseMeasurementCm(sim_xyz=(4.4, -0.7, 18.3), real_xyz=(-3.2, 11.55, 30.1)),
    "pose_a": ToolPoseMeasurementCm(sim_xyz=(10.0, 4.9, 13.0), real_xyz=(4.7, 16.7, 18.3)),
    "pose_b": ToolPoseMeasurementCm(sim_xyz=(10.3, -13.1, 12.0), real_xyz=(-14.1, 14.7, 10.6)),
    "pose_c": ToolPoseMeasurementCm(sim_xyz=(-0.7, 4.4, 18.3), real_xyz=(-3.2, 11.55, 30.1)),
}


def get_joint_pose_deg(name: str) -> JointPoseDeg:
    key = _normalize_pose_name(name)
    try:
        return dict(JOINT_POSES_DEG[key])
    except KeyError as exc:
        raise KeyError(f"Unknown named robot pose: {name}") from exc


def get_measurement_cm(name: str) -> ToolPoseMeasurementCm:
    key = _normalize_pose_name(name)
    try:
        return MEASURED_TOOL_POSES_CM[key]
    except KeyError as exc:
        raise KeyError(f"Unknown measured tool pose: {name}") from exc


def _normalize_pose_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")

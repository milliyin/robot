import json
from pathlib import Path
from typing import Dict, Iterable, Tuple


Vector3 = Tuple[float, float, float]


def save_taught_point(
    path: str,
    name: str,
    joint_angles_deg: Dict[str, float],
    tool_xyz_m: Iterable[float],
) -> None:
    output_path = Path(path)
    points = _load_points(output_path)
    point_name = name.strip().upper()
    xyz = tuple(float(value) for value in tool_xyz_m)
    if point_name not in {"A", "B", "C"}:
        raise ValueError(f"Unsupported taught point: {name}")
    if len(xyz) != 3:
        raise ValueError("tool_xyz_m must contain exactly three coordinates")

    points[point_name] = {
        "joint_angles_deg": {
            joint: float(angle) for joint, angle in sorted(joint_angles_deg.items())
        },
        "tool_xyz_m": list(xyz),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(points, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(output_path)


def _load_points(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Taught points file must contain a JSON object: {path}")
    return data

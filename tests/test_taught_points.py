import json
import sys
import types

from robot.taught_points import save_taught_point


fake_simulation_module = types.ModuleType("simulation.pybullet_sim")
fake_simulation_module.PyBulletSim = object
sys.modules.setdefault("simulation.pybullet_sim", fake_simulation_module)

import main


class FakeController:
    state_deg = {"s1": 10.0, "s2": 20.0, "s3": 30.0, "s4": 40.0, "s5": 50.0}

    def get_tool_pose(self):
        return (0.1, -0.2, 0.3), (0.0, 0.0, 0.0, 1.0)


def test_save_taught_point_preserves_other_points_and_replaces_selected_point(tmp_path):
    path = tmp_path / "points.json"
    joints = {"s1": 1, "s2": 2}

    save_taught_point(str(path), "A", joints, (0.1, 0.2, 0.3))
    save_taught_point(str(path), "B", joints, (0.4, 0.5, 0.6))
    save_taught_point(str(path), "a", joints, (0.7, 0.8, 0.9))

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["A"]["tool_xyz_m"] == [0.7, 0.8, 0.9]
    assert data["B"]["tool_xyz_m"] == [0.4, 0.5, 0.6]
    assert data["A"]["joint_angles_deg"] == {"s1": 1.0, "s2": 2.0}


def test_teach_point_saves_controller_pose(tmp_path, capsys):
    path = tmp_path / "points.json"

    main.teach_point(FakeController(), "b", str(path))

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["B"]["tool_xyz_m"] == [0.1, -0.2, 0.3]
    assert data["B"]["joint_angles_deg"] == FakeController.state_deg
    assert "Saved point B" in capsys.readouterr().out

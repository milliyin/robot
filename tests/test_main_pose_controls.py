import main
import pytest


class FakeController:
    def __init__(self):
        self.state_deg = {"s1": 0.0, "s2": 0.0, "s3": 0.0, "s4": 0.0, "s5": 0.0}
        self.poses = []
        self.gripper_openings = []
        self.calibration = type("Calibration", (), {"gripper": {"max_opening_m": 0.052}})()

    def set_pose_deg(self, pose):
        self.state_deg.update(pose)
        self.poses.append(dict(pose))

    def set_gripper_opening_m(self, opening):
        self.gripper_openings.append(opening)


def test_move_to_named_pose_interpolates_to_pose_a(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 5)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)

    controller = FakeController()

    main.move_to_named_pose(controller, "pose_a")

    assert len(controller.poses) == 5
    assert controller.poses[-1] == {"s1": 20.0, "s2": 20.0, "s3": 30.0, "s4": 0.0, "s5": 0.0}


def test_move_to_named_pose_interpolates_to_pose_c(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 5)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)

    controller = FakeController()

    main.move_to_named_pose(controller, "pose_c")

    assert len(controller.poses) == 5
    assert controller.poses[-1] == {
        "s1": 95.0,
        "s2": -53.713004,
        "s3": 70.206658,
        "s4": 86.573269,
        "s5": 0.0,
    }


def test_move_to_named_pose_interpolates_to_t0(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 5)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)

    controller = FakeController()

    main.move_to_named_pose(controller, "t0")

    assert len(controller.poses) == 5
    assert controller.poses[-1] == {
        "s1": 1.941486,
        "s2": -57.0,
        "s3": 132.725653,
        "s4": 7.994506,
        "s5": 0.0,
    }


def test_move_to_named_pose_interpolates_to_t1(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 5)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)

    controller = FakeController()

    main.move_to_named_pose(controller, "t1")

    assert len(controller.poses) == 5
    assert controller.poses[-1] == {
        "s1": -34.066183,
        "s2": 38.234047,
        "s3": 90.873353,
        "s4": 0.0,
        "s5": 90.0,
    }


def test_move_to_named_pose_interpolates_to_t2(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 5)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)

    controller = FakeController()

    main.move_to_named_pose(controller, "t2")

    assert len(controller.poses) == 5
    assert controller.poses[-1] == {
        "s1": -38.146365,
        "s2": 46.884684,
        "s3": 68.533575,
        "s4": 0.0,
        "s5": 90.0,
    }


def test_t2_and_t3_use_the_same_joint_pose():
    assert main.get_joint_pose_deg("t3") == main.get_joint_pose_deg("t2")


def test_t2_opens_gripper_and_t3_closes_it_30_percent(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 1)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)
    controller = FakeController()

    main.move_to_named_pose_with_gripper(controller, "t2", closed_fraction=0.0)
    main.move_to_named_pose_with_gripper(controller, "t3", closed_fraction=0.3)

    assert controller.gripper_openings == pytest.approx([0.052, 0.0364])

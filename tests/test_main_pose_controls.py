import main
import pytest
import sys
import types


class FakeCalibration:
    gripper = {
        "max_opening_m": 0.052,
        "open_pwm": 250,
        "closed_pwm": 400,
    }

    def gripper_opening_to_pwm(self, opening):
        closed_pwm = self.gripper["closed_pwm"]
        open_pwm = self.gripper["open_pwm"]
        max_opening = self.gripper["max_opening_m"]
        return round(closed_pwm + opening / max_opening * (open_pwm - closed_pwm))


class FakeController:
    def __init__(self):
        self.state_deg = {"s1": 0.0, "s2": 0.0, "s3": 0.0, "s4": 0.0, "s5": 0.0}
        self.poses = []
        self.gripper_openings = []
        self.gripper_opening_m = 0.052
        self.calibration = FakeCalibration()

    def set_pose_deg(self, pose):
        self.state_deg.update(pose)
        self.poses.append(dict(pose))

    def set_gripper_opening_m(self, opening):
        self.gripper_opening_m = opening
        self.gripper_openings.append(opening)

    def get_tool_pose(self):
        return (0.214, -0.156, 0.145), (0.0, 0.0, 0.0, 1.0)


def test_move_to_named_pose_interpolates_to_pose_a(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 5)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)

    controller = FakeController()

    main.move_to_named_pose(controller, "pose_a")

    assert len(controller.poses) == 5
    assert controller.poses[-1] == {"s1": 20.0, "s2": 20.0, "s3": 30.0, "s4": 0.0, "s5": 0.0}


def test_pose_motion_duration_controls_step_count(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.04)

    main.configure_pose_motion(4.0)

    assert main.POSE_STEPS == 100


def test_named_pose_uses_smooth_ease_in_and_out(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 4)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)
    controller = FakeController()

    main.move_to_named_pose(controller, "pose_a")

    assert controller.poses[0]["s1"] == pytest.approx(3.125)
    assert controller.poses[1]["s1"] == pytest.approx(10.0)
    assert controller.poses[-1]["s1"] == pytest.approx(20.0)


def test_pose_duration_argument_rejects_non_positive_values():
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["--pose-duration", "0"])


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
        "s1": -36.066,
        "s2": 44.234,
        "s3": 76.873,
        "s4": -35.0,
        "s5": 96.0,
    }


def test_move_to_named_pose_interpolates_to_t4(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 5)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)

    controller = FakeController()

    main.move_to_named_pose(controller, "t4")

    assert len(controller.poses) == 5
    assert controller.poses[-1] == {
        "s1": 1.941486,
        "s2": -57.0,
        "s3": 132.725653,
        "s4": 7.994506,
        "s5": 100.0,
    }


def test_move_to_named_pose_interpolates_to_t5(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 5)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)

    controller = FakeController()

    main.move_to_named_pose(controller, "t5")

    assert len(controller.poses) == 5
    assert controller.poses[-1] == {
        "s1": 31.941,
        "s2": -35.0,
        "s3": 132.726,
        "s4": -35.0,
        "s5": 100.0,
    }


def test_move_to_named_pose_interpolates_to_t6(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 5)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)

    controller = FakeController()

    main.move_to_named_pose(controller, "t6")

    assert len(controller.poses) == 5
    assert controller.poses[-1] == {
        "s1": 41.941,
        "s2": -1.0,
        "s3": 126.726,
        "s4": -28.0,
        "s5": 104.0,
    }


def test_t6_and_t7_use_the_same_joint_pose():
    assert main.get_joint_pose_deg("t7") == main.get_joint_pose_deg("t6")


def test_t2_and_t3_use_the_same_joint_pose():
    assert main.get_joint_pose_deg("t3") == main.get_joint_pose_deg("t2")


def test_t2_opens_gripper_and_t3_closes_it_84_6_percent(monkeypatch):
    monkeypatch.setattr(main, "POSE_STEPS", 1)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)
    controller = FakeController()

    main.move_to_named_pose_with_gripper(controller, "t2", closed_fraction=0.0)
    main.move_to_named_pose_with_gripper(controller, "t3", closed_fraction=0.846)

    assert controller.gripper_openings == pytest.approx([0.052, 0.008008])


def test_t3_gripper_remains_84_6_percent_closed_through_t4(monkeypatch, capsys):
    monkeypatch.setattr(main, "POSE_STEPS", 1)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)
    controller = FakeController()

    main.move_to_transition(controller, "t3", closed_fraction=0.846)
    main.move_to_transition(controller, "t4")

    assert controller.gripper_opening_m == pytest.approx(0.008008)
    assert controller.gripper_openings == pytest.approx([0.008008])
    assert capsys.readouterr().out.count("84.6% closed") == 2


def test_t0_transition_always_fully_opens_gripper(monkeypatch, capsys):
    monkeypatch.setattr(main, "POSE_STEPS", 1)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)
    controller = FakeController()
    controller.gripper_opening_m = 0.0

    main.move_to_transition(controller, "t0")

    assert controller.gripper_opening_m == pytest.approx(0.052)
    assert controller.gripper_openings == pytest.approx([0.052])
    assert "0.0% closed" in capsys.readouterr().out


def test_t5_explicitly_sets_gripper_to_100_percent_closed(monkeypatch, capsys):
    monkeypatch.setattr(main, "POSE_STEPS", 1)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)
    controller = FakeController()

    main.move_to_transition(controller, "t5", closed_fraction=1.0)

    assert controller.gripper_opening_m == pytest.approx(0.0)
    assert controller.gripper_openings == pytest.approx([0.0])
    output = capsys.readouterr().out
    assert "100.0% closed" in output
    assert "opening=0.0000 m" in output
    assert "PWM=400" in output


def test_t6_fully_closes_gripper_and_t7_fully_opens(monkeypatch, capsys):
    monkeypatch.setattr(main, "POSE_STEPS", 1)
    monkeypatch.setattr(main, "POSE_STEP_DELAY_S", 0.0)
    controller = FakeController()

    main.move_to_transition(controller, "t6", closed_fraction=1.0)
    main.move_to_transition(controller, "t7", closed_fraction=0.0)

    assert controller.gripper_openings == pytest.approx([0.0, 0.052])
    output = capsys.readouterr().out
    assert "100.0% closed, opening=0.0000 m, PWM=400" in output
    assert "0.0% closed, opening=0.0520 m, PWM=250" in output


def test_pickup_sequence_runs_t0_through_t4_with_expected_gripper_states(monkeypatch):
    calls = []
    monkeypatch.setattr(
        main,
        "move_to_transition",
        lambda controller, name, closed_fraction=None: calls.append((name, closed_fraction)),
    )

    main.run_pickup_sequence(FakeController())

    assert calls == [
        ("t0", 0.0),
        ("t1", None),
        ("t2", 0.0),
        ("t3", 0.846),
        ("t4", None),
    ]


def test_drop_sequence_runs_t5_through_t0_and_finishes_fully_open(monkeypatch):
    calls = []
    monkeypatch.setattr(
        main,
        "move_to_transition",
        lambda controller, name, closed_fraction=None: calls.append((name, closed_fraction)),
    )

    main.run_drop_sequence(FakeController())

    assert calls == [
        ("t5", 1.0),
        ("t6", 1.0),
        ("t7", 0.0),
        ("t0", 0.0),
    ]


def test_gesture_control_maps_open_palm_and_fist_and_ignores_unknown(monkeypatch):
    actions = []
    detector_args = {}
    fake_detector = types.ModuleType("gesture.gesture_detector")

    def run_detector(**kwargs):
        detector_args.update(kwargs)
        kwargs["on_gesture"]("Open Palm")
        kwargs["on_gesture"]("Unknown")
        kwargs["on_gesture"]("Fist")

    fake_detector.run_detector = run_detector
    monkeypatch.setitem(sys.modules, "gesture.gesture_detector", fake_detector)
    monkeypatch.setattr(main, "run_pickup_sequence", lambda controller: actions.append("pickup"))
    monkeypatch.setattr(main, "run_drop_sequence", lambda controller: actions.append("drop"))
    args = types.SimpleNamespace(
        gesture_camera="csi",
        camera_index=2,
        gesture_delay=10.0,
    )

    main.run_gesture_control(FakeController(), args)

    assert actions == ["pickup", "drop"]
    assert detector_args["camera_type"] == "csi"
    assert detector_args["camera_index"] == 2
    assert detector_args["delay_seconds"] == 10.0


def test_s6_display_includes_percentage_opening_and_pwm(capsys):
    controller = FakeController()
    controller.gripper_opening_m = 0.008008

    main.print_s6_state(controller)

    assert capsys.readouterr().out == (
        "S6 gripper: 84.6% closed, opening=0.0080 m, PWM=377\n"
    )


def test_print_robot_state_includes_joint_angles_and_tool_xyz(capsys):
    controller = FakeController()
    controller.state_deg.update({"s1": 1.25, "s2": -2.5, "s5": 90.0})

    main.print_robot_state(controller)

    output = capsys.readouterr().out
    assert "S1=1.250 deg" in output
    assert "S2=-2.500 deg" in output
    assert "S5=90.000 deg" in output
    assert "tool0 xyz: 0.214, -0.156, 0.145 m" in output
    assert "S6 gripper: 0.0% closed, opening=0.0520 m, PWM=250" in output

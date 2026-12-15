import unittest

import numpy as np

from ml.gesture_callback import gesture_to_command
from ml.command_gate import GestureCommandGate
from ml.mock_robot_pipeline import (
    Detection,
    MockRobotController,
    build_parser,
    emit_mock_command,
)
from ml.smoothing import GestureSmoother


def detection(label: str, confidence: float = 1.0) -> Detection:
    return Detection(np.zeros((21, 3)), "Right", label, confidence, 0.0)


def smoothers(window_size: int = 1):
    return (
        GestureSmoother(0.8, window_size=window_size, hand_lost_frames=1),
        GestureSmoother(0.8, window_size=window_size, hand_lost_frames=1),
    )


def smoothers_with_hand_lost_frames(hand_lost_frames: int):
    return (
        GestureSmoother(0.8, window_size=1, hand_lost_frames=hand_lost_frames),
        GestureSmoother(0.8, window_size=1, hand_lost_frames=hand_lost_frames),
    )


class MockRobotPipelineTest(unittest.TestCase):
    def test_accepts_explicit_tensorrt_engine(self) -> None:
        args = build_parser().parse_args(
            ["--backend", "tensorrt", "--engine", "model.engine"]
        )

        self.assertEqual(args.backend, "tensorrt")
        self.assertEqual(args.engine.name, "model.engine")
        self.assertEqual(args.mediapipe_width, 320)
        self.assertEqual(args.mediapipe_height, 240)

    def test_existing_gesture_mapping(self) -> None:
        self.assertEqual(gesture_to_command("Open Palm"), "pickup")
        self.assertEqual(gesture_to_command("Fist"), "drop")
        self.assertIsNone(gesture_to_command("Unknown"))

    def test_single_hand_emits_mapped_command(self) -> None:
        controller = MockRobotController()
        display_smoother, command_smoother = smoothers()
        gate = GestureCommandGate(0.0)

        emitted = emit_mock_command(
            [detection("Open Palm")], display_smoother, command_smoother, controller, gate, 0.0
        )

        self.assertEqual(emitted, "Open Palm")
        self.assertEqual(controller.commands, ["pickup"])

        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 10000.0)
        self.assertEqual(controller.commands, ["pickup"])

        emit_mock_command([detection("Unknown")], display_smoother, command_smoother, controller, gate, 10001.0)
        emit_mock_command([detection("Fist")], display_smoother, command_smoother, controller, gate, 10002.0)
        self.assertEqual(controller.commands, ["pickup", "drop"])

    def test_no_hand_emits_no_command(self) -> None:
        controller = MockRobotController()
        display_smoother, command_smoother = smoothers()
        gate = GestureCommandGate(0.0)

        emitted = emit_mock_command([], display_smoother, command_smoother, controller, gate, 0.0)

        self.assertEqual(emitted, "Unknown")
        self.assertEqual(controller.commands, [])

    def test_two_hands_emit_no_command(self) -> None:
        controller = MockRobotController()
        display_smoother, command_smoother = smoothers()
        gate = GestureCommandGate(0.0)

        emitted = emit_mock_command(
            [detection("Open Palm"), detection("Fist")], display_smoother, command_smoother, controller, gate, 0.0
        )

        self.assertEqual(emitted, "Unknown")
        self.assertEqual(controller.commands, [])

    def test_no_hand_rearms_same_gesture(self) -> None:
        controller = MockRobotController()
        display_smoother, command_smoother = smoothers()
        gate = GestureCommandGate(0.0)

        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 0.0)
        emit_mock_command([], display_smoother, command_smoother, controller, gate, 1.0)
        emit_mock_command([], display_smoother, command_smoother, controller, gate, 1001.0)
        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 1002.0)

        self.assertEqual(controller.commands, ["pickup", "pickup"])

    def test_short_hand_loss_does_not_rearm_held_gesture(self) -> None:
        controller = MockRobotController()
        display_smoother, command_smoother = smoothers_with_hand_lost_frames(3)
        gate = GestureCommandGate(0.0)

        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 0.0)
        emit_mock_command([], display_smoother, command_smoother, controller, gate, 1.0)
        emit_mock_command([], display_smoother, command_smoother, controller, gate, 2.0)
        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 3.0)

        self.assertEqual(controller.commands, ["pickup"])

    def test_configured_hand_loss_rearms_held_gesture(self) -> None:
        controller = MockRobotController()
        display_smoother, command_smoother = smoothers_with_hand_lost_frames(3)
        gate = GestureCommandGate(0.0)

        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 0.0)
        emit_mock_command([], display_smoother, command_smoother, controller, gate, 1.0)
        emit_mock_command([], display_smoother, command_smoother, controller, gate, 2.0)
        emit_mock_command([], display_smoother, command_smoother, controller, gate, 3.0)
        emit_mock_command([], display_smoother, command_smoother, controller, gate, 1003.0)
        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 1004.0)

        self.assertEqual(controller.commands, ["pickup", "pickup"])

    def test_hold_time_requires_persistent_smoothed_gesture(self) -> None:
        controller = MockRobotController()
        display_smoother, command_smoother = smoothers()
        gate = GestureCommandGate(300.0)

        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 0.0)
        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 299.0)
        self.assertEqual(controller.commands, [])
        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 300.0)
        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 10000.0)

        self.assertEqual(controller.commands, ["pickup"])

    def test_open_palm_to_fist_emits_two_different_commands(self) -> None:
        controller = MockRobotController()
        display_smoother, command_smoother = smoothers()
        gate = GestureCommandGate(0.0)

        emit_mock_command([detection("Open Palm")], display_smoother, command_smoother, controller, gate, 0.0)
        emit_mock_command([detection("Fist")], display_smoother, command_smoother, controller, gate, 1.0)

        self.assertEqual(controller.commands, ["pickup", "drop"])

    def test_class_oscillation_does_not_repeat_commands_before_rearm(self) -> None:
        controller = MockRobotController()
        display_smoother, command_smoother = smoothers()
        gate = GestureCommandGate(0.0)

        for index, label in enumerate(
            ("Open Palm", "Fist", "Open Palm", "Fist", "Open Palm", "Fist")
        ):
            emit_mock_command(
                [detection(label)],
                display_smoother,
                command_smoother,
                controller,
                gate,
                float(index),
            )

        self.assertEqual(controller.commands, ["pickup", "drop"])

    def test_rearm_clears_emitted_gesture_history(self) -> None:
        gate = GestureCommandGate(0.0)

        self.assertEqual(gate.update("Open Palm", 0.0), "Open Palm")
        self.assertEqual(gate.update("Fist", 1.0), "Fist")
        self.assertIsNone(gate.update("Open Palm", 2.0))
        gate.reset()
        self.assertEqual(gate.update("Open Palm", 3.0), "Open Palm")

    def test_short_absence_does_not_rearm(self) -> None:
        gate = GestureCommandGate(0.0, rearm_ms=1000.0)

        self.assertEqual(gate.update("Open Palm", 0.0), "Open Palm")
        self.assertFalse(gate.observe_absence(100.0))
        self.assertFalse(gate.observe_absence(1099.0))
        self.assertIsNone(gate.update("Open Palm", 1100.0))

    def test_sustained_absence_rearms(self) -> None:
        gate = GestureCommandGate(0.0, rearm_ms=1000.0)

        self.assertEqual(gate.update("Open Palm", 0.0), "Open Palm")
        self.assertFalse(gate.observe_absence(100.0))
        self.assertTrue(gate.observe_absence(1100.0))
        self.assertEqual(gate.update("Open Palm", 1101.0), "Open Palm")

    def test_classified_unknown_does_not_rearm_same_gesture(self) -> None:
        gate = GestureCommandGate(300.0)

        self.assertIsNone(gate.update("Open Palm", 0.0))
        self.assertEqual(gate.update("Open Palm", 300.0), "Open Palm")
        self.assertIsNone(gate.update("Unknown", 400.0))
        self.assertIsNone(gate.update("Open Palm", 500.0))

        self.assertIsNone(gate.update("Unknown", 600.0))
        self.assertIsNone(gate.update("Unknown", 900.0))
        self.assertIsNone(gate.update("Open Palm", 1201.0))

        gate.reset()
        self.assertIsNone(gate.update("Open Palm", 1202.0))
        self.assertEqual(gate.update("Open Palm", 1502.0), "Open Palm")


if __name__ == "__main__":
    unittest.main()

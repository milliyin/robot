import argparse
import os
import select
import sys
import time

from hardware.arduino_serial import ArduinoSerial
from hardware.jetson_pca9685 import JetsonPCA9685
from robot.calibration import Calibration
from robot.controller import RobotController
from robot.poses import get_joint_pose_deg
from robot.taught_points import save_taught_point
from simulation.pybullet_sim import PyBulletSim
from traning.ml.gesture_callback import gesture_to_command


STEP_DEG = 2.0
GRIPPER_STEP_M = 0.004
DEFAULT_POSE_DURATION_S = 3.0
POSE_STEPS = 75
POSE_STEP_DELAY_S = 0.04
DEFAULT_TAUGHT_POINTS_PATH = "config/taught_points.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manual robot arm digital twin runner")
    parser.add_argument("--hardware", action="store_true", help="Mirror safe PWM commands to Arduino")
    parser.add_argument("--port", default="COM6", help="Arduino serial port")
    parser.add_argument("--jetson-pca9685", action="store_true", help="Mirror safe PWM commands directly to PCA9685 over Jetson I2C")
    parser.add_argument("--i2c-address", type=lambda value: int(value, 0), default=0x40, help="PCA9685 I2C address for Jetson mode")
    parser.add_argument("--no-gui", action="store_true", help="Run PyBullet in DIRECT mode")
    parser.add_argument("--teach-points", action="store_true", help="Save the current pose as point A, B, or C")
    parser.add_argument("--points-file", default=DEFAULT_TAUGHT_POINTS_PATH, help="Output JSON file used by teaching mode")
    parser.add_argument(
        "--pose-duration",
        type=positive_float,
        default=DEFAULT_POSE_DURATION_S,
        help="Seconds used for smooth named-pose movements (default: 3.0)",
    )
    parser.add_argument(
        "--gesture-control",
        action="store_true",
        help="Use Open Palm for pickup and Fist for drop with PyBullet and Jetson PCA9685",
    )
    parser.add_argument(
        "--gesture-camera",
        choices=("auto", "webcam", "csi"),
        default="auto",
        help="Camera used by gesture control (default: auto)",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index for gesture control")
    parser.add_argument(
        "--gesture-delay",
        type=positive_float,
        default=10.0,
        help="Seconds before gesture detection resumes after a robot sequence (default: 10)",
    )
    parser.add_argument(
        "--gesture-backend",
        choices=("rule_based", "pytorch", "onnx", "tensorrt"),
        default="rule_based",
        help="Gesture classifier backend (default: rule_based)",
    )
    parser.add_argument(
        "--gesture-smoothing",
        action="store_true",
        help="Enable optional confidence threshold and temporal majority voting",
    )
    parser.add_argument("--gesture-confidence", type=float, default=0.80)
    parser.add_argument("--gesture-command-threshold", type=float)
    parser.add_argument("--gesture-window", type=int, default=7)
    parser.add_argument("--gesture-hand-lost", type=int, default=3)
    parser.add_argument("--gesture-min-hold-ms", type=float, default=300.0)
    parser.add_argument("--gesture-rearm-ms", type=float, default=1000.0)
    return parser


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def print_help(teaching: bool = False) -> None:
    print("Setup: pip install -r requirements.txt")
    print("Jetson setup: pip install -r requirements-jetson.txt")
    print("Simulation: python main.py")
    print("Hardware: python main.py --hardware --port COM6")
    print("Jetson: python main.py --jetson-pca9685")
    print("Teach points: python main.py --teach-points")
    if teaching:
        print(
            "Teaching keys: use joint controls below, press A/B/C to save the current "
            "pose, X to inspect it, Esc to quit"
        )
        pose_keys = "a/b/c save points A/B/C"
    else:
        pose_keys = "a Pose A, b Pose B, c Pose C"
    print(
        "Keys: 1/q S1, 2/w S2, 3/e S3, 4/r S4, 5/t S5, "
        f"o/p gripper, h home, {pose_keys}, z T0, v T1, g T2 open, "
        "f T3 84.6% closed, j T4, k T5 fully closed, "
        "l T6 fully closed, m T7 open, y pickup sequence, u drop sequence, "
        "x pose, Esc quit"
    )


def main() -> None:
    args = build_parser().parse_args()
    configure_pose_motion(args.pose_duration)
    print_help(teaching=args.teach_points)
    print(f"Named-pose movement duration: {args.pose_duration:.2f} seconds")

    calibration = Calibration("config/servo_calibration.json")
    sim = PyBulletSim(gui=not args.no_gui)
    hardware = create_hardware_backend(args)
    if args.gesture_control and hardware is None:
        sim.close()
        raise RuntimeError("Gesture control requires a connected Jetson PCA9685 backend")

    controller = RobotController(calibration, sim=sim, hardware=hardware)
    try:
        if args.gesture_control:
            run_gesture_control(controller, args)
        else:
            run_keyboard_loop(controller, teach_points=args.teach_points, points_file=args.points_file)
    finally:
        if hardware is not None:
            hardware.close()
        sim.close()


def create_hardware_backend(args):
    gesture_control = getattr(args, "gesture_control", False)
    use_jetson_pca9685 = args.jetson_pca9685 or gesture_control
    if args.hardware and use_jetson_pca9685:
        raise ValueError("Choose either --hardware for Arduino or --jetson-pca9685 for direct I2C, not both")

    if args.hardware:
        hardware = ArduinoSerial(port=args.port)
        if not hardware.connected:
            print(f"Hardware disabled: could not open {args.port}: {hardware.error}")
            return None
        return hardware

    if use_jetson_pca9685:
        hardware = JetsonPCA9685(address=args.i2c_address)
        if not hardware.connected:
            print(f"Jetson PCA9685 disabled: could not open I2C address {hex(args.i2c_address)}: {hardware.error}")
            return None
        return hardware

    return None


def run_gesture_control(controller: RobotController, args) -> None:
    from gesture.gesture_detector import run_detector

    def handle_gesture(gesture):
        command = gesture_to_command(gesture)
        if command == "pickup":
            run_pickup_sequence(controller)
        elif command == "drop":
            run_drop_sequence(controller)

    print("Gesture control: Open Palm = pickup, Fist = drop, Unknown = no action")
    run_detector(
        camera_type=args.gesture_camera,
        camera_index=args.camera_index,
        delay_seconds=args.gesture_delay,
        on_gesture=handle_gesture,
        backend=getattr(args, "gesture_backend", "rule_based"),
        smoothing=getattr(args, "gesture_smoothing", False),
        confidence_threshold=getattr(args, "gesture_confidence", 0.80),
        command_threshold=getattr(args, "gesture_command_threshold", None),
        smoothing_window=getattr(args, "gesture_window", 7),
        hand_lost_frames=getattr(args, "gesture_hand_lost", 3),
        min_hold_ms=getattr(args, "gesture_min_hold_ms", 300.0),
        rearm_ms=getattr(args, "gesture_rearm_ms", 1000.0),
    )


def run_keyboard_loop(
    controller: RobotController,
    teach_points: bool = False,
    points_file: str = DEFAULT_TAUGHT_POINTS_PATH,
) -> None:
    bindings = {
        "1": ("s1", STEP_DEG),
        "q": ("s1", -STEP_DEG),
        "2": ("s2", STEP_DEG),
        "w": ("s2", -STEP_DEG),
        "3": ("s3", STEP_DEG),
        "e": ("s3", -STEP_DEG),
        "4": ("s4", STEP_DEG),
        "r": ("s4", -STEP_DEG),
        "5": ("s5", STEP_DEG),
        "t": ("s5", -STEP_DEG),
    }

    with KeyboardReader() as keyboard:
        while True:
            char = keyboard.read_key()
            if char is None:
                time.sleep(0.02)
                continue

            if char == "\x1b":
                break
            char = char.lower()
            if char in bindings:
                joint, delta = bindings[char]
                controller.set_joint_deg(joint, controller.state_deg[joint] + delta)
            elif char == "o":
                controller.set_gripper_opening_m(controller.gripper_opening_m + GRIPPER_STEP_M)
            elif char == "p":
                controller.set_gripper_opening_m(controller.gripper_opening_m - GRIPPER_STEP_M)
            elif char == "h":
                move_to_named_pose(controller, "home")
                controller.set_gripper_opening_m(controller.calibration.gripper["max_opening_m"])
            elif teach_points and char in {"a", "b", "c"}:
                teach_point(controller, char, points_file)
            elif char == "a":
                move_to_named_pose(controller, "pose_a")
            elif char == "b":
                move_to_named_pose(controller, "pose_b")
            elif char == "c":
                move_to_named_pose(controller, "pose_c")
            elif char == "z":
                move_to_transition(controller, "t0", closed_fraction=0.0)
            elif char == "v":
                move_to_transition(controller, "t1")
            elif char == "g":
                move_to_transition(controller, "t2", closed_fraction=0.0)
            elif char == "f":
                move_to_transition(controller, "t3", closed_fraction=0.846)
            elif char == "j":
                move_to_transition(controller, "t4")
            elif char == "k":
                move_to_transition(controller, "t5", closed_fraction=1.0)
            elif char == "l":
                move_to_transition(controller, "t6", closed_fraction=1.0)
            elif char == "m":
                move_to_transition(controller, "t7", closed_fraction=0.0)
            elif char == "y":
                run_pickup_sequence(controller)
            elif char == "u":
                run_drop_sequence(controller)
            elif char == "x":
                print_robot_state(controller)


def print_robot_state(controller: RobotController) -> None:
    position, _ = controller.get_tool_pose()
    angles = ", ".join(
        f"{joint.upper()}={angle:.3f} deg"
        for joint, angle in sorted(controller.state_deg.items())
    )
    print(f"joint angles: {angles}")
    print(f"tool0 xyz: {position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f} m")
    print_s6_state(controller)


def print_s6_state(controller: RobotController) -> None:
    max_opening = float(controller.calibration.gripper["max_opening_m"])
    opening = float(controller.gripper_opening_m)
    closed_percent = (1.0 - opening / max_opening) * 100.0
    pwm = controller.calibration.gripper_opening_to_pwm(opening)
    closed_percent_text = f"{closed_percent:.2f}".rstrip("0")
    if closed_percent_text.endswith("."):
        closed_percent_text += "0"
    print(
        f"S6 gripper: {closed_percent_text}% closed, "
        f"opening={opening:.4f} m, PWM={pwm}"
    )


def teach_point(controller: RobotController, name: str, points_file: str) -> None:
    position, _ = controller.get_tool_pose()
    save_taught_point(points_file, name, controller.state_deg, position)
    angles = ", ".join(
        f"{joint}={angle:.3f}" for joint, angle in sorted(controller.state_deg.items())
    )
    print(
        f"Saved point {name.upper()} to {points_file}: "
        f"xyz=({position[0]:.6f}, {position[1]:.6f}, {position[2]:.6f}) m; {angles}"
    )


class KeyboardReader:
    def __init__(self):
        self._is_windows = os.name == "nt"
        self._old_settings = None

    def __enter__(self):
        if not self._is_windows and sys.stdin.isatty():
            import termios
            import tty

            self._old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._old_settings is not None:
            import termios

            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_settings)

    def read_key(self):
        if self._is_windows:
            import msvcrt

            if not msvcrt.kbhit():
                return None
            return msvcrt.getch().decode("ascii", errors="ignore")

        if not sys.stdin.isatty():
            return None
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return None
        return sys.stdin.read(1)


def move_to_named_pose(controller: RobotController, name: str) -> None:
    target = get_joint_pose_deg(name)
    start = dict(controller.state_deg)
    for step in range(1, POSE_STEPS + 1):
        progress = step / POSE_STEPS
        ratio = progress * progress * (3.0 - 2.0 * progress)
        intermediate = {
            joint: start[joint] + (target[joint] - start[joint]) * ratio
            for joint in target
        }
        controller.set_pose_deg(intermediate)
        time.sleep(POSE_STEP_DELAY_S)


def configure_pose_motion(duration_s: float) -> None:
    global POSE_STEPS
    if duration_s <= 0.0:
        raise ValueError("duration_s must be greater than zero")
    POSE_STEPS = max(1, round(duration_s / POSE_STEP_DELAY_S))


def move_to_named_pose_with_gripper(
    controller: RobotController,
    name: str,
    closed_fraction: float,
) -> None:
    if closed_fraction < 0.0 or closed_fraction > 1.0:
        raise ValueError("closed_fraction must be between 0.0 and 1.0")
    move_to_named_pose(controller, name)
    max_opening = controller.calibration.gripper["max_opening_m"]
    controller.set_gripper_opening_m(max_opening * (1.0 - closed_fraction))


def move_to_transition(
    controller: RobotController,
    name: str,
    closed_fraction=None,
) -> None:
    if name.strip().lower() == "t0":
        closed_fraction = 0.0
    if closed_fraction is None:
        move_to_named_pose(controller, name)
    else:
        move_to_named_pose_with_gripper(controller, name, closed_fraction)
    print_s6_state(controller)


def run_pickup_sequence(controller: RobotController) -> None:
    print("Starting pickup sequence: T0 -> T1 -> T2 -> T3 -> T4")
    move_to_transition(controller, "t0", closed_fraction=0.0)
    move_to_transition(controller, "t1")
    move_to_transition(controller, "t2", closed_fraction=0.0)
    move_to_transition(controller, "t3", closed_fraction=0.846)
    move_to_transition(controller, "t4")
    print("Pickup sequence complete")


def run_drop_sequence(controller: RobotController) -> None:
    print("Starting drop sequence: T5 -> T6 -> T7 -> T0")
    move_to_transition(controller, "t5", closed_fraction=1.0)
    move_to_transition(controller, "t6", closed_fraction=1.0)
    move_to_transition(controller, "t7", closed_fraction=0.0)
    move_to_transition(controller, "t0", closed_fraction=0.0)
    print("Drop sequence complete")


if __name__ == "__main__":
    main()

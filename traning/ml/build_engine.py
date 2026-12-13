"""Build a TensorRT engine from ONNX on the target Jetson."""

import argparse
import subprocess
from pathlib import Path
from typing import Optional, Sequence

try:
    import tensorrt as trt
except ImportError:
    trt = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a TensorRT gesture engine.")
    parser.add_argument("--onnx", type=Path, default=Path("models/gesture_classifier.onnx"))
    parser.add_argument("--engine", type=Path, default=Path("models/gesture_classifier.engine"))
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--workspace", type=int, default=256, help="Workspace in MB")
    parser.add_argument("--trtexec", action="store_true", help="Build with trtexec instead of Python")
    parser.add_argument("--timing-output", type=Path, default=Path("results/trtexec_timing.txt"))
    return parser


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    fp16: bool = False,
    workspace_mb: int = 256,
) -> None:
    """Build with the TensorRT 8.2 explicit-batch builder API."""
    if trt is None:
        raise RuntimeError(
            "TensorRT is unavailable. Run this command on the Jetson after "
            "installing the JetPack-provided TensorRT Python package."
        )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parsing failed:\n" + "\n".join(errors))
    config = builder.create_builder_config()
    config.max_workspace_size = int(workspace_mb) << 20
    if fp16:
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("This TensorRT platform does not report fast FP16 support.")
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape("landmarks", (1, 63), (1, 63), (32, 63))
    config.add_optimization_profile(profile)
    engine = builder.build_engine(network, config)
    if engine is None:
        raise RuntimeError("TensorRT 8.2 builder returned no engine.")
    serialized = engine.serialize()
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))


def run_trtexec(
    onnx_path: Path,
    engine_path: Path,
    timing_output: Path,
    fp16: bool = False,
    workspace_mb: int = 256,
) -> None:
    """Run trtexec and save complete build/timing output."""
    command = [
        "trtexec",
        "--onnx={}".format(onnx_path),
        "--saveEngine={}".format(engine_path),
        "--workspace={}".format(int(workspace_mb)),
        "--explicitBatch",
        "--shapes=landmarks:1x63",
    ]
    if fp16:
        command.append("--fp16")
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    timing_output.parent.mkdir(parents=True, exist_ok=True)
    timing_output.write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            "trtexec failed with exit code {}. See {}".format(
                result.returncode, timing_output
            )
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workspace <= 0:
        raise ValueError("--workspace must be positive.")
    if args.trtexec:
        run_trtexec(
            args.onnx,
            args.engine,
            args.timing_output,
            args.fp16,
            args.workspace,
        )
    else:
        build_engine(args.onnx, args.engine, args.fp16, args.workspace)
    print(f"Wrote TensorRT engine to {args.engine}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

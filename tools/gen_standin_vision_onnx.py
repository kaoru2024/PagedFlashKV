#!/usr/bin/env python3
"""Generate a small stand-in "vision encoder" ONNX graph for PagedFlashKV Phase 3.

This is NOT SigLIP. It is a miniature CNN with the same interface shape a vision
encoder has (NCHW float input -> fixed-size feature vector), used to exercise the
TensorRT executor, the two-context ping-pong pipeline and the feature cache on
hardware where a real SigLIP engine is not available. The graph deliberately
mixes convolution, pooling and a GEMM so the timing is representative of a real
encoder's kernel mix rather than a single matmul.

Usage: tools/gen_standin_vision_onnx.py --out models/standin_vision.onnx
"""
import argparse
import pathlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build(height: int = 64, width: int = 64, channels: int = 3, feature_dim: int = 64) -> onnx.ModelProto:
    rng = np.random.default_rng(20261209)

    def init(name, shape):
        return numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32), name)

    # Conv1: 3 -> 16, k3 s1 p1 ; then pool /2 ; Conv2: 16 -> 32, k3 s2 p1 ;
    # GlobalAveragePool -> [1, 32, 1, 1] ; Flatten -> [1, 32] ; Gemm -> [1, 64]
    w1 = init("w1", (16, channels, 3, 3))
    b1 = numpy_helper.from_array(np.zeros(16, dtype=np.float32), "b1")
    w2 = init("w2", (32, 16, 3, 3))
    b2 = numpy_helper.from_array(np.zeros(32, dtype=np.float32), "b2")
    wfc = init("wfc", (32, feature_dim))
    bfc = numpy_helper.from_array(np.zeros(feature_dim, dtype=np.float32), "bfc")

    nodes = [
        helper.make_node("Conv", ["image", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Conv", ["p1", "w2", "b2"], ["c2"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("GlobalAveragePool", ["r2"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "wfc", "bfc"], ["features"], alpha=1.0, beta=1.0, transB=0),
    ]
    graph = helper.make_graph(
        nodes,
        "pfkv_standin_vision_encoder",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, channels, height, width])],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, feature_dim])],
        [w1, b1, w2, b2, wfc, bfc],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the stand-in vision encoder ONNX")
    parser.add_argument("--out", default="models/standin_vision.onnx")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--feature-dim", type=int, default=64)
    args = parser.parse_args()

    model = build(args.height, args.width, args.channels, args.feature_dim)
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)
    print(f"wrote {path} ({path.stat().st_size} bytes), input [1,{args.channels},{args.height},{args.width}] -> features [1,{args.feature_dim}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

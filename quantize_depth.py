"""Convert the bundled FP32 depth checkpoint into a compact CPU ONNX checkpoint."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from assets import MODEL, MODEL_INT8, ROOT, sha256, verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / MODEL_INT8.path)
    args = parser.parse_args(argv)
    try:
        from onnx import checker
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as error:
        parser.error(f"Install onnx==1.18.0 before converting the model. {error}")

    source = ROOT / MODEL.path
    if not verified(source, MODEL):
        parser.error("The bundled source checkpoint is missing or has a different hash")
    if args.output.resolve() == source.resolve():
        parser.error("Choose a separate output path for the INT8 checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".quantize-", dir=args.output.parent) as folder:
        staged = Path(folder) / "model.onnx"
        quantize_dynamic(source, staged, per_channel=True, op_types_to_quantize=["MatMul"],
                         weight_type=QuantType.QInt8, extra_options={"MatMulConstBOnly": True})
        checker.check_model(staged)
        staged.replace(args.output)
    print(f"{sha256(args.output)}  {args.output}")


if __name__ == "__main__":
    main()

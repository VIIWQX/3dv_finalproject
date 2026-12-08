"""Download or verify pinned reconstruction checkpoints."""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co"


@dataclass(frozen=True)
class Asset:
    path: str
    url: str
    size: int
    sha256: str


FIXED_MODEL = Asset(
    "weights/depth-anything-v2-metric-small-indoor.onnx",
    f"{HF}/kornia/depth-anything/resolve/86f40563e7e87a0839be758988aa804930409a61/depth-anything-v2-metric-small-indoor.onnx",
    99774771, "50dbcac7a6d667e365a3ceffdf51cc497aa5e06b6d2c1d5824c252640fbf5bf3",
)
MODEL = Asset(
    "weights/da2_metric_hypersim_vits.onnx",
    f"{HF}/CodeChefJeff/depth2depth-vits-hypersim/resolve/c7f42ff8331a5eb77521a234858cdd93252badc3/da2_metric_hypersim_vits.onnx",
    101177651, "beaeaeacdb66fc067fc82dd30463b255549367dc251d6cdff3db31bc3edf0750",
)
MODEL_INT8 = Asset(
    "weights/da2_metric_hypersim_vits_int8.onnx", "",
    37485340, "8b4f32541bd1b2c3f6435012bd5f92e7a90b6ce1f4678df3ba64e8fc84da087d",
)
MOGE2 = Asset(
    "weights/moge2_vits.onnx",
    f"{HF}/Ruicheng/moge-2-vits-normal-onnx/resolve/e50ffda41565591092adea54c6ac83d6212e1e23/model.onnx",
    140852051, "24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0",
)
LAMA = Asset(
    "weights/lama_512.onnx",
    f"{HF}/opencv/inpainting_lama/resolve/aee6d22f0a13e5e35af1c9a1c3afd62841fc6f3f/inpainting_lama_2025jan.onnx",
    92591623, "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path, asset):
    return path.is_file() and path.stat().st_size == asset.size and sha256(path) == asset.sha256


def fetch(asset, root, hf_base):
    local = root / asset.path
    if verified(local, asset):
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    partial = local.with_suffix(local.suffix + ".part")
    url = hf_base + asset.url[len(HF):] if asset.url.startswith(HF + "/") else asset.url
    command = ["curl", "-fLsS", "--retry", "3", "--connect-timeout", "20",
               "--speed-limit", "1024", "--speed-time", "120", "--output", str(partial)]
    if not verified(partial, asset):
        if partial.is_file() and 0 < partial.stat().st_size < asset.size:
            resumed = subprocess.run([*command, "--continue-at", "-", url], check=False)
            if resumed.returncode and resumed.returncode not in (33, 36):
                raise RuntimeError(f"Download interrupted for {asset.path}. Run the same command to resume.")
        if not verified(partial, asset):
            subprocess.run([*command, url], check=True)
    if not verified(partial, asset):
        raise RuntimeError(f"Checksum mismatch for {asset.path}")
    partial.replace(local)
    return local


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scene3d assets", description=__doc__)
    parser.add_argument("group", choices=("model", "model-fixed", "moge2", "lama"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--hf-base", default=HF, help="Optional Hugging Face mirror URL")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    assets = {"model": (MODEL,), "model-fixed": (FIXED_MODEL,), "moge2": (MOGE2,), "lama": (LAMA,)}[args.group]
    for asset in assets:
        try:
            if args.verify_only:
                path = args.root / asset.path
                if not verified(path, asset):
                    raise RuntimeError(f"Missing or invalid required file {path}")
            else:
                path = fetch(asset, args.root, args.hf_base.rstrip("/"))
        except (OSError, subprocess.CalledProcessError, RuntimeError) as error:
            parser.error(str(error))
        print(f"Verified {path} ({asset.size:,} bytes)", flush=True)


def quantize(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scene3d quantize-model",
                                     description="Build a compact CPU ONNX checkpoint.")
    parser.add_argument("--output", type=Path, default=ROOT / MODEL_INT8.path)
    args = parser.parse_args(argv)
    try:
        from onnx import checker
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as error:
        parser.error(f"Install onnx==1.18.0 before converting the model. {error}")

    source = ROOT / MODEL.path
    if not verified(source, MODEL):
        parser.error("The source checkpoint is missing or has a different hash")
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

"""Download or verify pinned reconstruction checkpoints."""

import argparse
from dataclasses import dataclass
import hashlib
import json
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

    def local_path(self, root):
        path = root / self.path
        legacy = root / "weights" / path.name
        return legacy if not path.exists() and legacy.is_file() else path


CHECKPOINTS = {
    name: Asset(**spec)
    for name, spec in json.loads((ROOT / "model" / "checkpoints.json").read_text(encoding="utf-8")).items()
}
MODEL = CHECKPOINTS["model"]
MODEL_INT8 = CHECKPOINTS["model-int8"]
MOGE2 = CHECKPOINTS["moge2"]
LAMA = CHECKPOINTS["lama"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path, asset):
    return path.is_file() and path.stat().st_size == asset.size and sha256(path) == asset.sha256


def fetch(asset, root, hf_base):
    existing = asset.local_path(root)
    if verified(existing, asset):
        return existing
    local = root / asset.path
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
    parser.add_argument("group", choices=[name for name, asset in CHECKPOINTS.items() if asset.url])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--hf-base", default=HF, help="Optional Hugging Face mirror URL")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    asset = CHECKPOINTS[args.group]
    try:
        if args.verify_only:
            path = asset.local_path(args.root)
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

    source = MODEL.local_path(ROOT)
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

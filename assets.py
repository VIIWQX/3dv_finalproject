"""Download or verify the pinned model and NYU data files."""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent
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
NYU_REVISION = "2b4471db5a52a26f2b6e36d1b980dd270b0f97cf"
NYU_REPO = f"{HF}/datasets/dronefreak/NYUv2/resolve/{NYU_REVISION}/data"
NYU = (
    Asset("data/nyuv2_test.parquet", f"{NYU_REPO}/test-00000-of-00001.parquet", 476805827,
          "9b65aabfb004bd80e0de16b1b9d5fa21a2907ada17730c8988919fef6381e258"),
    Asset("data/nyuv2_train-00000-of-00002.parquet", f"{NYU_REPO}/train-00000-of-00002.parquet", 289458722,
          "2a4345f188a7dbcef6df61d6688025aab0202c6566c6ec2d0bd2df69d651c876"),
    Asset("data/nyuv2_train-00001-of-00002.parquet", f"{NYU_REPO}/train-00001-of-00002.parquet", 291576691,
          "25515bceba1e2e282fbb51e924ae7f48173abf1de50d8304916d5cb6683037b6"),
    Asset("data/splits.mat", "https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat", 2626,
          "6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee"),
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("model", "model-fixed", "moge2", "lama", "nyu"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--hf-base", default=HF, help="Optional Hugging Face mirror URL")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    assets = {"model": (MODEL,), "model-fixed": (FIXED_MODEL,), "moge2": (MOGE2,), "lama": (LAMA,), "nyu": NYU}[args.group]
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


if __name__ == "__main__":
    main()

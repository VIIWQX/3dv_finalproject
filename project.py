"""Single-image indoor scene reconstruction, assets, and evaluation."""

import argparse
import importlib
from pathlib import Path
import sys

from assets import FIXED_MODEL, LAMA, MODEL, MODEL_INT8, MOGE2, verified


ROOT = Path(__file__).resolve().parent
VERSION = "3.1.0"
COMMANDS = {
    "run": ("reconstruct", "Reconstruct a scene from a photo"),
    "demo": (None, "Rebuild the bundled TUM office example"),
    "assets": ("assets", "Fetch or verify the model or NYU dataset"),
    "fetch-tum": ("fetch_tum", "Fetch and verify an official TUM RGB-D sequence"),
    "evaluate-tum": ("evaluate_tum", "Render and score held-out TUM camera views"),
    "evaluate-route": ("evaluate_geometry_route", "Score the MoGe-2 route and normal prior on matched TUM views"),
    "evaluate-completion": ("evaluate_background", "Score missing pixels before and after local 3D completion"),
    "train-patch-texture": ("train_patch_texture", "Train a patch-color corrector with held-out TUM RGB supervision"),
    "scenegen": ("scenegen_bridge", "Prepare masked SceneGen inputs and merge its GLB with a reconstruction"),
    "scenegen-demo": ("scenegen_demo", "Build the offline object gallery and 3D turntable"),
    "evaluate-nyu": ("evaluate_nyu", "Evaluate single-view depth on NYU"),
    "fit-scale": ("fit_nyu_scale", "Fit a metric scale on the official NYU training split"),
    "quantize-model": ("quantize_depth", "Build the optional INT8 depth checkpoint"),
    "viewer": ("make_viewer", "Build an offline HTML viewer from a GLB"),
    "verify": ("verify_scene", "Read back the generated geometry, depth maps, and videos"),
    "report": ("summarize_results", "Summarize full NYU and TUM experiment runs"),
    "fingerprint": ("replay_fingerprint", "Check a benchmark replay against the reference results"),
    "doctor": (None, "Check the local runtime and model"),
}


def demo(argv):
    parser = argparse.ArgumentParser(prog="project.py demo", description=COMMANDS["demo"][1])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "demo")
    parser.add_argument("--threads", type=int, default=1)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--int8", action="store_true", help="Use the bundled compact INT8 model")
    backend.add_argument("--moge2", action="store_true", help="Use the MoGe-2 route")
    parser.add_argument("--complete-background", action="store_true", help="Complete nearby gaps with LaMa")
    parser.add_argument("--texture-prior", nargs="?", const="", help="Use the bundled or supplied trained texture prior")
    args = parser.parse_args(argv)
    from reconstruct import main as reconstruct

    options = [str(ROOT / "examples" / "office.png"), "--output", str(args.output), "--threads", str(args.threads),
               "--camera", str(ROOT / "examples" / "office_camera.json"), "--viewer", "--video"]
    if args.complete_background:
        options += ["--complete-background"]
    if args.texture_prior is not None:
        options.append("--texture-prior")
        if args.texture_prior:
            options.append(args.texture_prior)
    if args.moge2:
        options += ["--backend", "moge2"]
    else:
        model = MODEL_INT8 if args.int8 else MODEL
        profile = "nyu_scale_int8.json" if args.int8 else "nyu_scale.json"
        options += ["--model", str(ROOT / model.path), "--calibration", str(ROOT / "profiles" / profile)]
    reconstruct(options)


def doctor(argv):
    parser = argparse.ArgumentParser(prog="project.py doctor", description=COMMANDS["doctor"][1])
    parser.add_argument("--model", type=Path, default=ROOT / MODEL.path)
    args = parser.parse_args(argv)
    if sys.version_info < (3, 10):
        parser.error("Python 3.10 or later is required")
    for name in ("numpy", "scipy", "PIL", "numba", "trimesh", "onnxruntime", "imageio_ffmpeg"):
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError) as error:
            parser.error(f"Cannot load {name}: {error}. Install requirements.txt in this environment.")
        print(f"{name} {module.__version__}")
    if not any(verified(args.model, asset) for asset in (MODEL, MODEL_INT8, MOGE2, LAMA, FIXED_MODEL)):
        parser.error(f"Missing or unverified project checkpoint at {args.model}. "
                     "Try project.py assets with model, moge2 or lama, or project.py quantize-model for INT8.")
    print(f"Verified {args.model}")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    methods = {"demo": demo, "doctor": doctor}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="Commands\n" + "\n".join(f"  {k:16} {v[1]}" for k, v in COMMANDS.items()))
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("command", choices=COMMANDS, nargs="?")
    if not args or args[0] in ("--help", "-h"):
        parser.print_help()
        return
    command = parser.parse_args(args[:1]).command
    handler = methods.get(command)
    if handler is None:
        handler = importlib.import_module(COMMANDS[command][0]).main
    handler(args[1:])


if __name__ == "__main__":
    main()

"""Reconstruct a textured indoor 3D scene from one RGB image."""

import argparse
from importlib import import_module
import sys


COMMANDS = {
    "run": ("pipeline", "main", "Reconstruct an indoor scene"),
    "assets": ("models", "main", "Fetch or verify model checkpoints"),
    "quantize-model": ("models", "quantize", "Build an optional INT8 depth checkpoint"),
    "scenegen": ("objects", "main", "Prepare, generate or register foreground objects"),
    "viewer": ("rendering", "viewer_main", "Embed a GLB in an offline viewer"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m scene3d",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Commands\n" + "\n".join(f"  {command:16} {entry[2]}" for command, entry in COMMANDS.items()),
    )
    parser.add_argument("--version", action="version", version="3.1.0")
    parser.add_argument("command", choices=COMMANDS, nargs="?")
    command = parser.parse_args(args[:1]).command
    if command is None:
        parser.print_help()
        return
    module, name, _ = COMMANDS[command]
    getattr(import_module(f".{module}", __package__), name)(args[1:])


if __name__ == "__main__":
    main()

"""Command-line entry point; each subcommand documents its own configuration."""

from __future__ import annotations

import argparse
import importlib
import sys


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    commands = {
        "plot": ("plotting", "Regenerate final paper figures from measured aggregates"),
        "experiment": ("experiments", "Run, resume, or analyze the full-layout experiments"),
        "four-corner": ("four_corner", "Run the connected four-corner Figure 7/11 experiment"),
    }
    parser = argparse.ArgumentParser(
        prog="msc-multiplexing",
        description="In-patch multiplexing paper reproduction. Run a command with --help for details.",
    )
    parser.add_argument("command", choices=commands, help="; ".join(f"{k}: {v[1]}" for k, v in commands.items()))
    if not args or args[0] in {"-h", "--help"}:
        parser.print_help()
        return 0
    command = parser.parse_args(args[:1]).command
    module = importlib.import_module(f"msc_multiplexing.{commands[command][0]}")
    result = module.main(args[1:])
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())

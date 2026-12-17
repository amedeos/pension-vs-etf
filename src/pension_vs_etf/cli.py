"""Command line entry point: `pension-vs-etf`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pension_vs_etf import archive


def check(args: argparse.Namespace) -> int:
    """Check that every configured series is in the archive and can be read."""
    root = archive.data_dir(args.data_dir)
    if not root.is_dir():
        print(f"error: the archive folder {root} does not exist; pass --data-dir or set "
              f"{archive.ENV_VAR}", file=sys.stderr)
        return 2
    specs = archive.load_specs(args.config)
    statuses = archive.check(list(specs.values()), root)
    width = max(len(spec_id) for spec_id in specs)
    for status in statuses:
        if status.ok:
            print(f"{status.spec.id:<{width}}  {status.first} .. {status.last}  "
                  f"{status.rows:>6} rows  {status.spec.use}")
        else:
            print(f"{status.spec.id:<{width}}  {status.error}")
    problems = sum(not status.ok for status in statuses)
    print(f"{len(statuses)} series checked in {root}, {problems} with problems")
    return 1 if problems else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pension-vs-etf",
        description="Compare Fon.Te. Dinamico with ETF savings plans on MSCI World and ACWI.")
    parser.add_argument("--data-dir", help=(
        f"the data folder of the market-historical-data archive (default: ${archive.ENV_VAR}, "
        f"or {archive.DEFAULT_DATA_DIR})"))
    parser.add_argument("--config", type=Path, default=archive.DEFAULT_CONFIG,
                        help=f"the configured series (default: {archive.DEFAULT_CONFIG})")
    commands = parser.add_subparsers(dest="command", required=True)
    check_parser = commands.add_parser(
        "check", help="check that every configured series is in the archive")
    check_parser.set_defaults(func=check)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (archive.ArchiveError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

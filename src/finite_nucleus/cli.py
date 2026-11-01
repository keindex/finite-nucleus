"""Command-line entry point and JSON result presentation."""

import json
import sys

from finite_nucleus.commands.execution import execute
from finite_nucleus.commands.parser import build_parser


def main(argv=None):
    """Parse a subcommand, run it, and present its result."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = execute(args)
    except (ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")

    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(f"Saved {args.output.resolve()}; passed={result.get('passed', result.get('converged'))}")
    else:
        print(output, end="")
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())

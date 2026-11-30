"""Compatibility entry point for the safety pipeline."""

from .pipeline import build_parser, run


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()

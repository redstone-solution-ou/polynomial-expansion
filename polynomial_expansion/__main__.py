"""Print held_out_seeds.json from the generator, or write it with --write-held-out-seeds.

    python -m polynomial_expansion [--write-held-out-seeds]
"""
import argparse
import sys

from .questions import HELD_OUT_PATH, build_held_out_seeds, seeds_json


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-held-out-seeds", action="store_true", help="write held_out_seeds.json")
    args = parser.parse_args(argv)
    content = seeds_json(build_held_out_seeds())
    if args.write_held_out_seeds:
        HELD_OUT_PATH.write_text(content, encoding="utf-8")
    else:
        print(content, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())

import argparse
from pathlib import Path

from summarize_spatial_suitability import read_tiles, write_classes


def main():
    parser = argparse.ArgumentParser(description='Summarize suitability-score classes.')
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_classes(read_tiles(args.manifest), args.output)


if __name__ == "__main__":
    main()

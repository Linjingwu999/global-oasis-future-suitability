import argparse
from pathlib import Path

from summarize_spatial_suitability import read_tiles, write_ranks


def main():
    parser = argparse.ArgumentParser(description='Rank grid blocks by suitable area.')
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_ranks(read_tiles(args.manifest), args.output)


if __name__ == "__main__":
    main()

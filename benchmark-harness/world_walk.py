"""Walk through a built world: a contact sheet of eye-height views along a path.

The single-viewpoint renders (world_preview.py) cannot show whether a world
holds up when you walk into it, which is how the user judges it. This renders
a world's GLB on the GPU (viewfinder.world.walkthrough) from the start point
and from the world's own walking spots, looking ahead, left and back.

    python benchmark-harness/world_walk.py local-data/worlds/<id> --out walk.png [--holes]

``--holes`` paints in magenta every pixel where the dome shows through in a
direction that should hold land: what exploration has not filled yet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Re-exported for the harness scripts that build on them.
from viewfinder.world.walkthrough import PATH, build_renderer, load, path_for, walk_sheet  # noqa: E402,F401


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", type=Path, help="a world directory (local-data/worlds/<id>) or a .glb")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holes", action="store_true", help="paint unfilled land directions magenta")
    args = parser.parse_args(argv)
    walk_sheet(args.world, args.holes).save(args.out)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command line: exofinder build, train, evaluate, compare, score, export."""

import argparse

from . import __version__


def main():
    ask = argparse.ArgumentParser(prog="exofinder", description="Tell planets from impostors in Kepler data.")
    ask.add_argument("--version", action="version", version=__version__)
    steps = ask.add_subparsers(dest="step", required=True)

    build = steps.add_parser("build", help="download light curves from NASA and fold them")
    build.add_argument("--limit", type=int, help="use only this many stars, picked at random")
    build.add_argument("--workers", type=int, default=4, help="downloads at the same time (default 4)")
    build.add_argument("--shard", type=int, default=0, help="which share of the stars to do")
    build.add_argument("--shards", type=int, default=1, help="how many shares there are")
    build.add_argument("--keep-fits", action="store_true", help="keep the raw files (about 50 GB for all)")

    steps.add_parser("pack", help="join finished stars into data/views.npz")
    steps.add_parser("train", help="train the five networks")
    steps.add_parser("evaluate", help="score the unseen test stars")
    steps.add_parser("compare", help="train simpler models for comparison")
    steps.add_parser("export", help="write the model and examples used by the web page")

    score = steps.add_parser("score", help="score one signal from NASA's files")
    score.add_argument("name", help='a KOI such as K00351.07, or a planet such as "Kepler-90 i"')
    score.add_argument("--kic", type=int, help="the star's Kepler number, needed for planet names")

    args = ask.parse_args()
    if args.step == "build":
        from .dataset import build as run
        run(args.limit, args.shard, args.shards, args.workers, args.keep_fits)
    elif args.step == "pack":
        from .dataset import pack
        from .settings import DATASET
        pack(DATASET.parent / "parts")
    elif args.step == "train":
        from .train import train
        train()
    elif args.step == "evaluate":
        from .evaluate import evaluate, show
        show(evaluate())
    elif args.step == "compare":
        from .compare import compare
        compare()
    elif args.step == "export":
        from .export import export
        export()
    elif args.step == "score":
        from .score import draw, score_koi, score_planet
        if args.name.upper().startswith("K0"):
            result = score_koi(args.name.upper())
        elif args.kic:
            result = score_planet(args.name, args.kic)
        else:
            ask.error("add --kic with the star's Kepler number to score a planet by name")
        call = "a planet" if result["score"] >= result["cutoff"] else "an impostor"
        print(f"{args.name}: score {result['score']:.3f}, called {call} (cutoff {result['cutoff']})")
        print(f"dip {result['depth_ppm']:.0f} ppm deep, {result['transits']} transits in the data")
        print(f"views saved to {draw(result, args.name)}")


if __name__ == "__main__":
    main()

# ﹏𓊝﹏

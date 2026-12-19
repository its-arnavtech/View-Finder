"""``view-finder world``: build, serve and set up the World Engine."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

from .depth import DEFAULT_ESTIMATOR, DEPTH_ANYTHING_SMALL, ESTIMATORS, DepthModelUnavailable
from .profiles import PROFILES

logger = logging.getLogger("viewfinder.world")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="view-finder world",
        description="Build an explorable 3D world from a single photo.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    def depth_options(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--depth-model",
            choices=ESTIMATORS,
            default=DEFAULT_ESTIMATOR,
            help="depth estimator; 'heuristic' needs no model but is crude (default: %(default)s)",
        )
        sub.add_argument(
            "--depth-model-id",
            default=None,
            help=f"Hugging Face id for the Depth Anything checkpoint (default: {DEPTH_ANYTHING_SMALL}). "
            "Larger V2 checkpoints are CC-BY-NC licensed.",
        )
        sub.add_argument("--device", default="auto", help="auto | cpu | cuda (default: auto)")
        sub.add_argument(
            "--inpaint",
            choices=("auto", "lama", "none"),
            default="auto",
            help="fill hidden areas and the frame border with LaMa: auto uses it when installed "
            "(default: %(default)s)",
        )
        sub.add_argument(
            "--generate",
            choices=("auto", "on", "off"),
            default="auto",
            help="generate the full 360° world around the photo with an image model (SDXL, needs an "
            "NVIDIA GPU); auto uses it when installed (default: %(default)s)",
        )
        sub.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    build = commands.add_parser("build", help="build a world from a photo into .glb/.json(/.html)")
    build.add_argument("photo", type=Path, help="input still image")
    build.add_argument("--quality", choices=list(PROFILES), default="desktop", help="(default: %(default)s)")
    build.add_argument("--out", type=Path, default=None, help="output directory (default: beside the photo)")
    build.add_argument("--html", action="store_true", help="also write a standalone single-file HTML viewer")
    depth_options(build)

    serve = commands.add_parser("serve", help="serve the viewer + upload API (open it on your phone)")
    serve.add_argument("--host", default="127.0.0.1", help="bind address; 0.0.0.0 to allow phones on your LAN")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--store", type=Path, default=Path("local-data") / "worlds", help="where worlds are kept")
    serve.add_argument("--max-worlds", type=int, default=30, help="keep only the newest N worlds")
    serve.add_argument("--max-upload-mb", type=int, default=25)
    serve.add_argument("--quality", choices=list(PROFILES), default="mobile",
                       help="profile used when the client does not ask for one")
    serve.add_argument("--token", default=None, help="fixed access token (default: random when off-loopback)")
    serve.add_argument("--no-token", action="store_true",
                       help="disable the access token even on a LAN address (not recommended)")
    serve.add_argument("--tls-cert", type=Path, default=None,
                       help="PEM certificate; HTTPS enables Tilt on phones (browsers block motion on plain HTTP)")
    serve.add_argument("--tls-key", type=Path, default=None, help="PEM private key for --tls-cert")
    depth_options(serve)

    desktop = commands.add_parser(
        "desktop", help="run the engine for the desktop app (JSON lines on stdin/stdout; no network port)"
    )
    desktop.add_argument("--store", type=Path, required=True, help="where worlds are kept")
    desktop.add_argument("--max-worlds", type=int, default=30, help="keep only the newest N worlds")
    desktop.add_argument("--max-upload-mb", type=int, default=25)
    desktop.add_argument(
        "--gpu",
        choices=("nvidia", "any"),
        default="nvidia",
        help="nvidia: every GPU stage runs on the NVIDIA card or the engine refuses to start; "
        "any: the system's choice (default: %(default)s)",
    )
    depth_options(desktop)

    evaluate = commands.add_parser(
        "eval", help="build an evaluation set of photos and write a report to judge the engine by"
    )
    evaluate.add_argument("--set", type=Path, default=None,
                          help="evaluation set (default: benchmark-harness/world_eval_set.json)")
    evaluate.add_argument("--out", type=Path, default=None,
                          help="run directory (default: local-data/world-eval/runs/<date>-<quality>-<tier>)")
    evaluate.add_argument("--quality", choices=list(PROFILES), default="desktop", help="(default: %(default)s)")
    evaluate.add_argument("--tier", choices=("core", "full"), default="core",
                          help="core: the quick set; full: every photo (default: %(default)s)")
    evaluate.add_argument("--only", nargs="+", default=(), metavar="ID_OR_KIND",
                          help="only these photos, by id or kind (e.g. pine-lake, nature, built/road)")
    evaluate.add_argument("--force", action="store_true", help="rebuild photos that already have a result")
    evaluate.add_argument("--report-only", action="store_true", help="rewrite the report from the results in --out")
    evaluate.add_argument("--surround-cache", type=Path, default=Path("local-data") / "surround-cache",
                          help="generated panoramas are reused from here (default: %(default)s)")
    evaluate.add_argument("--allow-busy-gpu", action="store_true",
                          help="run even when another program holds GPU memory (the desktop app, a server); "
                          "builds may then spill out of GPU memory and run several times slower")
    depth_options(evaluate)

    setup = commands.add_parser(
        "setup",
        help="download the models once: depth (~100 MB), LaMa (~93 MB), scene CLIP (~1.7 GB), "
        "the SDXL surround generator (~7 GB) and its depth guidance (~0.55 GB)",
    )
    setup.add_argument("--no-generator", action="store_true", help="skip the ~9.3 GB generator, depth guidance and CLIP models")
    setup.add_argument("--flux", action="store_true",
                       help="also install the one-pass FLUX.2-klein panorama helper (its libraries and ~16 GB of "
                       "weights); turn it on with VIEWFINDER_PANORAMA=flux")
    setup.add_argument("--depth-model-id", default=DEPTH_ANYTHING_SMALL)
    setup.add_argument("-v", "--verbose", action="store_true")
    return parser


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    if not verbose:
        for noisy in ("transformers", "urllib3", "huggingface_hub", "PIL"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def _load(args: argparse.Namespace):
    from .depth import load_estimator
    from .fov import with_field_of_view

    estimator = load_estimator(args.depth_model, device=args.device, model_id=args.depth_model_id)
    # The photo's field of view from MoGe-2 when installed (fov.py).
    return with_field_of_view(estimator, args.device) if args.depth_model != "heuristic" else estimator


def _load_inpainter(args: argparse.Namespace):
    """The LaMa inpainter, or None. ``auto`` degrades to the rule-based fills
    when the model or ONNX Runtime is missing; ``lama`` insists."""
    from .inpaint import InpainterUnavailable, load_inpainter

    if args.inpaint == "none":
        return None
    try:
        return load_inpainter()
    except InpainterUnavailable as exc:
        if args.inpaint == "lama":
            raise
        logger.info("Inpainting off: %s", exc)
        return None


def _load_generator(args: argparse.Namespace):
    """(backend, classify) for the generated surround, or (None, None).
    ``auto`` falls back to the profile surround when the model, diffusers or
    a GPU is missing; ``on`` insists."""
    from .generate import GeneratorUnavailable, load_backend
    from .scene import clip_cached, load_scene_classifier

    if args.generate == "off":
        return None, None
    try:
        backend = load_backend()
    except GeneratorUnavailable as exc:
        if args.generate == "on":
            raise
        logger.info("Generated surround off: %s", exc)
        return None, None
    # On the CPU: the GPU memory goes to the generator (CLIP takes ~1 s there).
    classify = load_scene_classifier("cpu").classify if clip_cached() else None
    return backend, classify


# Above this much GPU memory in use before an evaluation starts, another
# program (the desktop app, a server) holds the models: two copies of SDXL do
# not fit in 8 GB.
BUSY_GPU_MIB = 2000


def _eval(args: argparse.Namespace) -> int:
    import datetime

    from . import evaluate
    from .generate import GeneratorUnavailable
    from .inpaint import InpainterUnavailable

    out = args.out or Path("local-data") / "world-eval" / "runs" / (
        f"{datetime.date.today().isoformat()}-{args.quality}-{args.tier}"
    )
    if args.report_only:
        results = evaluate.collect(out)
        if not results:
            print(f"error: no results under {out}", file=sys.stderr)
            return 2
        print(evaluate.write_report(results, out, {"quality": args.quality}))
        return 0
    photos = evaluate.select(evaluate.load_set(args.set or evaluate.DEFAULT_SET), args.tier, tuple(args.only))
    if not photos:
        print("error: no photo in the evaluation set matches", file=sys.stderr)
        return 2
    busy = evaluate.gpu_memory_used_mib()
    if busy is not None and busy > BUSY_GPU_MIB and not args.allow_busy_gpu:
        print(
            f"error: {busy / 1024:.1f} GB of GPU memory is already in use by another program (the desktop app "
            "or a world server?). Close it first, or pass --allow-busy-gpu.",
            file=sys.stderr,
        )
        return 1
    try:
        import psutil

        battery = psutil.sensors_battery()
        if battery is not None and not battery.power_plugged:
            print(f"warning: on battery ({battery.percent:.0f}%): builds run about half as fast and drain it",
                  file=sys.stderr)
    except Exception:
        pass
    try:
        estimator = _load(args)
        inpainter = _load_inpainter(args)
        generator, classify = _load_generator(args)
    except (DepthModelUnavailable, InpainterUnavailable, GeneratorUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    engine = evaluate.EngineParts(estimator, inpainter, generator, classify)
    print(f"Evaluating {len(photos)} photos at {args.quality} quality into {out}")
    results = evaluate.run(
        photos, out, args.quality, engine, args.surround_cache if generator is not None else None,
        force=args.force, log=lambda line: print(line, flush=True),
    )
    report = evaluate.write_report(results, out, {"quality": args.quality, "tier": args.tier})
    for group, row in evaluate.summary(results).items():
        print(f"  {group:8s} built {row['built']}/{row['photos']}, failed {row['failed']}, "
              f"median {row['median_minutes']} min")
    print(report)
    return 0 if all("error" not in r for r in results) else 1


def _build(args: argparse.Namespace) -> int:
    from .export import write_world
    from .ingest import ImageInputError
    from .generate import GeneratorUnavailable
    from .inpaint import InpainterUnavailable
    from .pipeline import build_world

    if not args.photo.is_file():
        print(f"error: input file not found: {args.photo}", file=sys.stderr)
        return 2
    try:
        estimator = _load(args)
        inpainter = _load_inpainter(args)
        generator, classify = _load_generator(args)
    except (DepthModelUnavailable, InpainterUnavailable, GeneratorUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    def progress(stage: str, fraction: float) -> None:
        if stage != "start":
            logger.debug("%-12s %3.0f%%", stage, fraction * 100)

    try:
        result = build_world(
            args.photo,
            profile=args.quality,
            estimator=estimator,
            inpainter=inpainter,
            generator=generator,
            classify=classify,
            progress=progress,
        )
    except ImageInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        logger.debug("build failed", exc_info=True)
        print(f"error: world build failed: {exc}", file=sys.stderr)
        return 1
    output_dir = args.out or args.photo.resolve().parent
    paths = write_world(result, output_dir, args.photo.stem, html=args.html)
    manifest = result.manifest
    layers = ", ".join(f"{name} {stats['triangles']:,}" for name, stats in manifest["layers"].items())
    print(
        f"World built ({manifest['profile']}, {manifest['depth']['estimator']}) in "
        f"{manifest['timings_ms']['total'] / 1000:.1f}s: {len(result.glb) / 1e6:.1f} MB"
    )
    print(f"  triangles: {layers}")
    for warning in manifest["warnings"]:
        print(f"  note: {warning}")
    for kind, path in paths.items():
        print(f"  {kind:<8} {path}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import faulthandler

    from .generate import GeneratorUnavailable
    from .inpaint import InpainterUnavailable
    from .server import ServeConfig, create_server, server_urls

    # A crash inside a GPU driver or native library otherwise ends a
    # long-running server with no trace at all.
    faulthandler.enable()

    if bool(args.tls_cert) != bool(args.tls_key):
        print("error: --tls-cert and --tls-key must be given together", file=sys.stderr)
        return 2
    try:
        estimator = _load(args)
        inpainter = _load_inpainter(args)
        generator, classify = _load_generator(args)
    except (DepthModelUnavailable, InpainterUnavailable, GeneratorUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    config = ServeConfig(
        host=args.host,
        port=args.port,
        store=args.store,
        max_worlds=args.max_worlds,
        max_upload_mb=args.max_upload_mb,
        default_quality=args.quality,
        token=args.token,
        require_token=False if args.no_token else None,
        tls_cert=args.tls_cert,
        tls_key=args.tls_key,
    )
    try:
        server = create_server(config, estimator, inpainter, generator=generator, classify=classify)
    except OSError as exc:
        print(f"error: cannot listen on {args.host}:{args.port} ({exc})", file=sys.stderr)
        return 1
    print("View Finder World Engine is running. Open on your phone or browser:")
    for url in server_urls(server, config):
        print(f"  {url}")
    if server.token:
        print(f"Access token: {server.token} (needed once per device; keep it to yourself)")
    elif args.host not in ("127.0.0.1", "localhost", "::1"):
        print("WARNING: no access token: anyone on this network can use the engine.")
    if args.host in ("127.0.0.1", "localhost", "::1"):
        print("Only this computer can connect. Use --host 0.0.0.0 to allow a phone on your Wi-Fi.")
    print(f"Depth: {estimator.describe()['estimator']} on {estimator.describe()['device']}.")
    if inpainter is None:
        print("Inpainting: off (rule-based fills). `view-finder world setup` installs LaMa.")
    else:
        print("Inpainting: LaMa.")
    if generator is None:
        print("Surround: soft colour profile. `view-finder world setup` installs the generator (needs an NVIDIA GPU).")
    else:
        print("Surround: generated 360° world (SDXL). Each world takes a few minutes.")
    print("Ctrl+C to stop.")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.runner.stop()
        server.server_close()
    return 0


def _desktop(args: argparse.Namespace) -> int:
    import faulthandler

    from .desktop import DesktopConfig, run

    faulthandler.enable()
    if args.gpu == "nvidia" and args.device == "auto":
        args.device = "cuda"  # depth on the NVIDIA card, never a fallback

    def load():
        estimator = _load(args)
        inpainter = _load_inpainter(args)
        generator, classify = _load_generator(args)
        return estimator, inpainter, generator, classify

    config = DesktopConfig(
        store=args.store, max_worlds=args.max_worlds, max_upload_mb=args.max_upload_mb, gpu=args.gpu
    )
    return run(config, load)


def _setup(args: argparse.Namespace) -> int:
    from . import inpaint
    from .depth import download_model, model_cached

    installed: list[str] = []
    if model_cached(args.depth_model_id):
        print(f"Depth model {args.depth_model_id} is already installed.")
    else:
        print(f"Downloading {args.depth_model_id} (~100 MB) into the Hugging Face cache…")
        try:
            installed += download_model(args.depth_model_id)
        except Exception as exc:
            print(f"error: download failed: {exc}", file=sys.stderr)
            return 1
    if inpaint.cached_model_path():
        print("Inpainting model (LaMa) is already installed.")
    else:
        print(f"Downloading {inpaint.LAMA_REPO} (~93 MB) into the Hugging Face cache…")
        try:
            installed.append(inpaint.download_model())
        except Exception as exc:
            print(f"error: download failed: {exc}", file=sys.stderr)
            return 1
    if not args.no_generator:
        from . import generate, scene

        for label, ready, fetch in (
            ("Scene model (CLIP ViT-L/14, ~1.7 GB)", scene.clip_cached, scene.download_model),
            ("Surround generator (SDXL inpainting, ~7 GB)", generate.models_cached, generate.download_models),
            ("Depth guidance (SDXL depth ControlNet, ~0.55 GB)", generate.control_cached, generate.download_control),
        ):
            if ready():
                print(f"{label} is already installed.")
                continue
            print(f"Downloading {label} into the Hugging Face cache…")
            try:
                result = fetch()
            except Exception as exc:
                print(f"error: download failed: {exc}", file=sys.stderr)
                return 1
            installed += result if isinstance(result, list) else [result]
    if getattr(args, "flux", False):
        from . import flux

        try:
            installed.append(str(flux.install()))
        except Exception as exc:
            print(f"error: the FLUX panorama helper could not be installed: {exc}", file=sys.stderr)
            return 1
    from . import fov

    if not fov.installed():
        print("note: MoGe is not installed, so photos without EXIF get the default lens. "
              "pip install --no-deps -r viewfinder/requirements-moge.txt")
    elif fov.model_cached():
        print("Field of view model (MoGe-2) is already installed.")
    else:
        print(f"Downloading {fov.MOGE_MODEL} (~1.3 GB) into the Hugging Face cache…")
        try:
            installed.append(fov.download_model())
        except Exception as exc:
            print(f"error: download failed: {exc}", file=sys.stderr)
            return 1
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print("note: onnxruntime is not installed, so LaMa stays off. "
              "pip install -r viewfinder/requirements-world.txt")
    if installed:
        print(json.dumps({"installed": installed}, indent=2))
    return 0


def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    _configure_logging(getattr(args, "verbose", False))
    return {"build": _build, "serve": _serve, "desktop": _desktop, "eval": _eval, "setup": _setup}[args.command](args)


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()

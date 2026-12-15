"""Render a range of samples for every variant of a dataset config.

All variants of a sample share the same seed, so the original, perturbed, counterfactual and
multiview videos show the same scene.

Example:
    python scripts/run_batch.py configs/slide.yaml --start_id 0 --num_samples 100 --gpus 0,1 --per_gpu 2
"""
import argparse
import itertools
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from scenarios import SEED_OFFSETS  # noqa: E402

DEFAULT_VARIANTS = {
    "original": {},
    "perturbation_0": {"perturbation": True, "perturb_variant": 0},
    "perturbation_1": {"perturbation": True, "perturb_variant": 1},
    "counterfactual": {"counterfactual": True},
    "multiview": {"num_views": 8, "disable_flow": True, "disable_depth": True, "disable_normal": True},
}


def to_cli(args):
    cli = []
    for key, value in args.items():
        if value is True:
            cli.append(f"--{key}")
        elif value is not False and value is not None:
            cli += [f"--{key}", str(value)]
    return cli


def parse_override(text):
    key, value = text.split("=", 1)
    return key, yaml.safe_load(value)


def check_outputs(sample, options):
    """Require every requested view and layer before marking the job complete."""
    views = options.get("num_views", 1)
    frames = options.get("frame_end", 81) - options.get("frame_start", 1) + 1
    if views < 1 or frames < 1:
        raise ValueError("Expected at least one view and one frame")
    files = ["metadata.json", "rgba.mp4"]
    for layer in ("segmentation", "depth", "normal", "flow"):
        if not options.get(f"disable_{layer}"):
            prefix = "forward_flow" if layer == "flow" else layer
            files.extend(f"{prefix}_{i:05d}.npz" for i in range(frames))
    for index in range(1, views + 1):
        directory = sample if views == 1 else sample / f"view_{index:02d}"
        for name in files:
            path = directory / name
            if path.stat().st_size == 0:
                raise OSError(f"Empty output: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--output_dir", type=Path, default=None, help="default: output/<config name>")
    parser.add_argument("--start_id", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--variants", nargs="+", default=None, help="subset of the config's variants")
    parser.add_argument("--gpus", type=str, default="0", help="comma-separated GPU ids; empty string renders on CPU")
    parser.add_argument("--per_gpu", type=int, default=1, help="concurrent samples per GPU")
    parser.add_argument("--set", nargs="+", type=parse_override, default=[], metavar="KEY=VALUE",
                        help="override generate.py arguments of every variant, e.g. --set num_objects=3")
    parser.add_argument("--overwrite", action="store_true", help="re-render samples that already exist")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    scenario = config["scenario"]
    common = {**config.get("args", {}), **dict(args.set)}
    variants = {**DEFAULT_VARIANTS, **config.get("variants", {})}
    variants = {name: v for name, v in variants.items() if v is not None}
    if args.variants:
        variants = {name: variants[name] for name in args.variants}
    output_dir = args.output_dir or ROOT / "output" / args.config.stem

    jobs = []
    skipped = 0
    for sample_id, (name, variant) in itertools.product(range(args.start_id, args.start_id + args.num_samples),
                                                       variants.items()):
        video_id = f"{scenario}_sample_{sample_id:06d}"
        out = output_dir / name
        options = {**common, **variant}
        marker = out / video_id / ".complete"
        signature = json.dumps(options, sort_keys=True)
        if not args.overwrite and marker.is_file() and marker.read_text() == signature:
            skipped += 1
            continue
        cmd = [sys.executable, str(ROOT / "sim" / "generate.py"), "--scenario", scenario,
               "--seed", str(SEED_OFFSETS[scenario] + sample_id), "--video_id", video_id,
               "--output_dir", str(out), *to_cli(options)]
        jobs.append((out / "logs" / f"{video_id}.log", cmd, marker, signature, options))

    gpus = [g for g in args.gpus.split(",") if g]
    slots = queue.Queue()
    for slot in (gpus or ["cpu"]) * args.per_gpu:
        slots.put(slot)

    def run(job):
        log_path, cmd, marker, signature, options = job
        slot = slots.get()
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, KUBRIC_USE_GPU="0" if slot == "cpu" else "1")
            if slot != "cpu":
                env["CUDA_VISIBLE_DEVICES"] = slot
            with open(log_path, "w") as log:
                # An interrupted overwrite must never leave a previous success marker.
                marker.unlink(missing_ok=True)
                rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            if rc == 0:
                check_outputs(marker.parent, options)
                pending = marker.with_suffix(".tmp")
                pending.write_text(signature)
                pending.replace(marker)
            status = "ok" if rc == 0 else f"FAILED rc={rc}"
        except (OSError, ValueError) as exc:
            rc = 1
            status = f"FAILED {exc}"
        finally:
            slots.put(slot)
        print(f"[{status}] {log_path.parent.parent.name}/{log_path.stem}", flush=True)
        return rc

    print(f"{len(jobs)} videos for {args.config.stem} -> {output_dir}", flush=True)
    with ThreadPoolExecutor(slots.qsize()) as pool:
        failed = sum(rc != 0 for rc in pool.map(run, jobs))
    print(f"done, {len(jobs) - failed} succeeded, {skipped} skipped, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

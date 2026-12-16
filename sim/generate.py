"""Generate one UATU-Prism video.

Example:
    KUBRIC_USE_GPU=1 python sim/generate.py --scenario slide --seed 6000000 --video_id 0 \
        --output_dir output/slide --texture_dir assets/textures
"""
import uuid

import kubric as kb

from scenarios import ASSETS_DIR, BLOCK_SCENARIOS, SCENARIOS


def parse_args():
    parser = kb.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--video_id", type=str, default=str(uuid.uuid4()))
    parser.add_argument("--scenario", type=str, required=True, choices=list(SCENARIOS))
    parser.add_argument("--num_threads", type=int, default=4)

    parser.add_argument("--kubasic_assets", type=str, default="gs://kubric-public/assets/KuBasic/KuBasic.json")
    parser.add_argument("--hdri_assets", type=str, default="gs://kubric-public/assets/HDRI_haven/HDRI_haven.json")
    parser.add_argument("--gso_assets", type=str, default="gs://kubric-public/assets/GSO/GSO.json")
    parser.add_argument("--gso_physics", type=str, default=str(ASSETS_DIR / "gso_physics.json"))
    parser.add_argument("--texture_dir", type=str, default=str(ASSETS_DIR / "textures"))
    parser.add_argument("--texture_manifest", type=str, default=str(ASSETS_DIR / "textures.json"))

    parser.add_argument("--background_mode", type=str, default="world", choices=["world", "dome"])
    parser.add_argument("--ground_mode", type=str, default="textured", choices=["textured", "none"])
    parser.add_argument("--focal_length", type=float, default=35.0)
    parser.add_argument("--sensor_width", type=float, default=32.0)
    parser.add_argument("--num_views", type=int, default=1)
    parser.add_argument("--disable_flow", action="store_true")
    parser.add_argument("--disable_depth", action="store_true")
    parser.add_argument("--disable_segmentation", action="store_true")
    parser.add_argument("--disable_normal", action="store_true")

    parser.add_argument("--num_objects", type=int, default=1)
    parser.add_argument("--num_static", type=int, default=2)
    parser.add_argument("--counterfactual", action="store_true")

    parser.add_argument("--perturbation", action="store_true")
    parser.add_argument("--perturb_target_speed_min", type=float, default=10.0)
    parser.add_argument("--perturb_target_speed_max", type=float, default=30.0)
    parser.add_argument("--perturb_start_min", type=int, default=16)
    parser.add_argument("--perturb_start_max", type=int, default=24)
    parser.add_argument("--num_perturbs", type=int, default=0,
                        help="number of force frames; 0 draws 1-3")
    parser.add_argument("--perturb_variant", type=int, default=0)
    parser.add_argument("--perturb_object_index", type=int, default=0,
                        help="dynamic object to push; -1 pushes every dynamic object")

    parser.add_argument("--min_layers", type=int, default=2)
    parser.add_argument("--max_layers", type=int, default=4)
    parser.add_argument("--jenga_perturb_target_speed_min", type=float, default=30.0)
    parser.add_argument("--jenga_perturb_target_speed_max", type=float, default=60.0)
    parser.add_argument("--jenga_perturb_force_scale", type=float, default=2.5)
    parser.add_argument("--jenga_perturb_min_frames", type=int, default=3)
    parser.add_argument("--min_control_points", type=int, default=2)
    parser.add_argument("--max_control_points", type=int, default=4)
    parser.add_argument("--domino_min_spacing", type=float, default=0.2)
    parser.add_argument("--domino_max_spacing", type=float, default=0.5)
    parser.add_argument("--domino_perturb_target_speed_min", type=float, default=10.0)
    parser.add_argument("--domino_perturb_target_speed_max", type=float, default=15.0)

    parser.add_argument("--realshot_asset", type=str, default=None,
                        help="replace the sliding object with this scanned asset (slide, slide_down, slide_collide)")
    parser.add_argument("--realshot_scale", type=float, default=3.0)
    parser.add_argument("--realshot_manifest", type=str, default=str(ASSETS_DIR / "realshot" / "realshot.json"))

    parser.set_defaults(resolution="832x480", frame_rate=16, frame_end=81)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.scenario in BLOCK_SCENARIOS:
        from blocks import BlocksSimulation as Sim
    elif args.realshot_asset:
        from realshot import RealshotSimulation as Sim
    else:
        from simulation import Simulation as Sim
    Sim(args).run()
    kb.done()


if __name__ == "__main__":
    main()

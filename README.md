# UATU-Prism ![UATU-Prism icon](assets/teasers/uatu-prism-icon-v2.svg)

![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)

> *"Time. Space. Reality. It's more than a linear path. It's a **prism** of endless possibility, where a single choice can branch out into infinite realities, creating alternate worlds from the ones you know."*
> — The Watcher (Uatu), Marvel Studios' *What If...?* (2021)

![UATU teaser](assets/teasers/UATU-Prism-Teaser.png)  
***Create your own endless possibilities with Uatu's prism.***

Simulation code in [UATU](https://arxiv.org/abs/2612.02444v1) for generating physical-interaction videos with [Kubric](https://github.com/google-research/kubric)
(PyBullet physics, Blender Cycles rendering). 
Every sample can be rendered as a *tetrad* of videos that share the same scene: 

- the original rollout,
- rollouts with an external force applied (perturbation),
- a rollout with one object removed (counterfactual), 
- and a multi-view rendering.



## Installation

The tested platform is Linux x86-64 with CPython 3.10. Clone the repository with its GPU-enabled
Kubric fork.

```bash
git clone --recursive https://github.com/kiddoray/UATU-Prism.git UATU-Prism
cd UATU-Prism
```

If you already cloned without `--recursive`, run `git submodule update --init --recursive` in the repository.

Create the environment with the graphics libraries Blender needs on headless Linux nodes.
The `python_abi` constraint keeps Conda on CPython when resolving the Blender dependencies.

```bash
conda create -n uatu-prism -c defaults -c conda-forge python=3.10 'python_abi=3.10=*_cp310' pip \
    xorg-libxxf86vm xorg-libxfixes xorg-libxi libxkbcommon libgl
conda activate uatu-prism
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install -r requirements.txt
python -m pip install --no-deps -e ./kubric
```

The requirements file points pip to the [Blender wheel directory](https://download.blender.org/pypi/bpy/)
for `bpy==3.6.0` and installs `openexr` for Kubric's `OpenEXR` and `Imath` imports.

### Headless Linux and SLURM

Repeat the `LD_LIBRARY_PATH` export after activating the environment in each new shell or job.
For an existing CPython 3.10 environment missing any of `libXxf86vm.so.1`, `libXfixes.so.3`,
`libXi.so.6`, `libxkbcommon.so.0` or `libGL.so.1`, install the libraries in that environment.

```bash
conda install -n uatu-prism -c defaults -c conda-forge python=3.10 'python_abi=3.10=*_cp310' \
    xorg-libxxf86vm xorg-libxfixes xorg-libxi libxkbcommon libgl
```

Verify the renderer imports on the machine that will run the simulation. This check needs no assets.

```bash
python -c 'import bpy, OpenEXR, Imath, pybullet; from kubric.renderer import Blender; print(bpy.app.version)'
```



## Assets


| Asset                                              | Source                                                                                                                                     |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| KuBasic shapes, GSO objects, HDRI backgrounds      | `gs://kubric-public/assets` (read directly; pass local manifests with `--kubasic_assets`, `--gso_assets`, `--hdri_assets` to use a mirror) |
| Ground and block textures (4K, Poly Haven)         | `python scripts/download_textures.py` (about 40 GB, stored in `assets/textures/`)                                                          |
| Table, Jenga block, GSO friction/restitution table | included in `assets`                                                                                                                       |
| Scanned mug in the paper                           | `assets/realshot`                                                                                                                          |


To mirror the Kubric assets locally: `gsutil -m cp -r gs://kubric-public/assets/{KuBasic,GSO,HDRI_haven}* <dir>`.

## Scenarios


| Scenario              | Description                                           |
| --------------------- | ----------------------------------------------------- |
| `simple`              | balls rolling into each other and static objects      |
| `slide`               | objects sliding on the ground                         |
| `slide_down`          | objects sliding off a table                           |
| `fall`                | objects dropped onto a stack                          |
| `throw`               | objects thrown at static objects                      |
| `parabola`            | an object on a ballistic arc                          |
| `slide_collide`       | an object sliding into a wall                         |
| `slide_slope`         | objects sliding down a ramp off a table               |
| `slide_linear_static` | an object sliding along a line through static objects |
| `slide_linear_slide`  | two sliding objects colliding head-on                 |
| `domino`              | a chain of dominoes on an S-curve                     |
| `jenga`               | a Jenga tower                                         |
| `jenga_collide`       | objects launched into a Jenga tower                   |


`slide`, `slide_down` and `slide_collide` can use the scanned mug in `assets/realshot` as the moving object
(`--realshot_asset handmade_rose_mug`).

## Generating data

A single video:

```bash
KUBRIC_USE_GPU=1 python sim/generate.py --scenario slide --seed 6000000 --video_id slide_sample_000000 \
    --output_dir output/slide/original
```

See `python sim/generate.py --help` for all options.

A batch of tetrads from a dataset config:

```bash
python scripts/run_batch.py configs/slide.yaml --start_id 0 --num_samples 100 --gpus 0,1 --per_gpu 2
```

`run_batch.py` renders each sample id in the range once per variant, all with the seed
`SEED_OFFSETS[scenario] + sample_id` (see `sim/scenarios.py`):


| Variant                            | Arguments                                                                         |
| ---------------------------------- | --------------------------------------------------------------------------------- |
| `original`                         | none                                                                              |
| `perturbation_0`, `perturbation_1` | `--perturbation --perturb_variant {0,1}` (same scene and timing, different force) |
| `counterfactual`                   | `--counterfactual`                                                                |
| `multiview`                        | `--num_views 8` (RGB and segmentation only)                                       |


A config sets the scenario, its arguments and optional variant overrides (`null` drops a variant):

```yaml
scenario: simple
args:
  num_objects: 2
  num_static: 0
variants:
  perturbation_0: {perturbation: true, perturb_variant: 0, perturb_object_index: -1}
```

Rerunning skips only samples with a matching `.complete` marker for the same generation options. 
Use `--overwrite` to force a rerun. The batch finishes the queued jobs and exits with status 1 if any
job failed, including rejected tower seeds. Check `<variant>/logs/<video_id>.log` for generator output.

Arguments can also be overridden on the command line, e.g. `--set num_objects=3 num_static=2`, and a subset of
variants can be rendered with `--variants original perturbation_0`. `scripts/slurm_example.sh` renders every config
as a SLURM array job.

## Output

```
output/<config>/<variant>/<scenario>_sample_<id>/
    metadata.json            scene, camera, objects with per-frame trajectories, collisions, perturbation
    rgba.mp4                 RGB video (H.264)
    segmentation_XXXXX.npz   uint16 instance ids
    depth_XXXXX.npz          float16
    normal_XXXXX.npz         uint16
    forward_flow_XXXXX.npz   float16
```

Multi-view samples hold one such directory per camera (`view_01` ... `view_08`). Each `.npz` stores its frame under
the key `data`.

### Frame numbering

Use the same zero-based video index `t` for decoded RGB frames, NPZ suffixes, `instances` trajectories
and every available `per_frame` array. For example, `frames[0]`, `segmentation_00000.npz` and
`obj["per_frame"]["positions"][0]` refer to the first rendered frame. Forward flow at `t` describes
motion toward `t + 1`. The final frame has no following RGB frame in the clip.

Each view's `metadata.json` includes a top-level `frame_info` object.


| Key                      | Default | Meaning                                                  |
| ------------------------ | ------- | -------------------------------------------------------- |
| `index_base`             | 0       | First video index                                        |
| `num_frames`             | 81      | Number of rendered frames and entries in each trajectory |
| `frame_rate`             | 16      | Video frames per second                                  |
| `simulation_frame_start` | 1       | First rendered Kubric frame, inclusive                   |
| `simulation_frame_end`   | 81      | Last rendered Kubric frame, inclusive                    |
| `initial_state_frame`    | 0       | Simulation frame of the initial object state             |


Convert with `simulation_frame = frame_info["simulation_frame_start"] + t`.
The default video indices 0 through 80 correspond to simulation frames 1 through 81.
The object-level `position`, `quaternion`, `velocity` and `angular_velocity` in `static_objects` and
`dynamic_objects` describe the initial state, even when the video begins later.

#### Perturbations

These keys apply to a single `perturbation` record or each record in a multi-force list.


| Key                      | Meaning                                                                                                                                       |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `reference_frame`        | Video index of the pre-force state used for `object_position` and `object_image_position`. It is `null` if that state falls outside the clip. |
| `start_frame`            | Inclusive video index of the first frame following a force application in the clip                                                            |
| `end_frame`              | Exclusive stop index for the video slice. It can equal the video length.                                                                      |
| `num_frames`             | Total number of force application intervals in the simulation                                                                                 |
| `simulation_start_frame` | Kubric frame of the pre-force state, where the first force interval begins                                                                    |
| `simulation_end_frame`   | Kubric frame reached at the end of the final force interval                                                                                   |


For example, a three-interval push from simulation frame 9 to 12 uses `frames[8]` as its reference
under the default rendering range. The three resulting states appear in `frames[9:12]`.
Motion can continue after the push ends.

```python
# p is one perturbation record
reference = frames[p["reference_frame"]] if p["reference_frame"] is not None else None
during_push = frames[p["start_frame"]:p["end_frame"]]
```

For a cropped render, the slice contains only the resulting states inside the video. It can be
shorter than `num_frames` or empty. Simulation timestamps always describe the full push.

#### Collisions

For each record in `events.collisions`, use `frames[event["frame"]]` to inspect the contact.
`simulation_frame` is the contact time rounded to the nearest Kubric frame. Contacts whose rounded
frame falls outside the rendered range are omitted. For example, simulation frame 14 maps to
video index 13 by default.

Older samples without `frame_info` may include simulation frame 0 in `per_frame` and use simulation
numbers in collision records. A matching batch completion marker skips regeneration. Use
`--overwrite` to regenerate those samples with the new metadata.

### Matching objects to segmentation masks

Use `segmentation_id` in `instances`, `static_objects`, `dynamic_objects` or each `perturbation` record
to select pixels in a saved mask. For example, to select the first instance in a view, use
`np.load("segmentation_00000.npz")["data"] == metadata["instances"][0]["segmentation_id"]`.
An occluded or out-of-frame object can have no matching pixels.

- Kubric uses the asset's explicit segmentation ID when set. Otherwise it uses the asset's zero-based
index in the full scene plus one. Zero is reserved for background.
- Collision pairs in `events.collisions[].instances` index the zero-based `instances` list, which
contains static objects followed by dynamic objects. This list omits other scene assets.
- `perturbation.object_id` identifies a PyBullet body. Use `perturbation.segmentation_id` for its mask.

IDs are shared across views of one simulation. Read the IDs from each variant's metadata because
removing an object can change the remaining labels.

## Acknowledgements

Thanks for these wonderful works: [Kubric](https://github.com/google-research/kubric), [Pisa-Experiments](https://github.com/vision-x-nyu/pisa-experiments), and [PhyCo](https://github.com/nnsriram97/phyco).

## License

Code: [MITNC-1.0](LICENSE). The `kubric` submodule remains under Apache-2.0. Assets keep their original licenses (Kubric assets, Poly Haven CC0, scanned mug CC BY 4.0).
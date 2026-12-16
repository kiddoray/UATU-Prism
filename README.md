# UATU-sim

Simulation code in [UATU](https://arxiv.org/abs/2612.02444v1) for generating physical-interaction videos with [Kubric](https://github.com/google-research/kubric)
(PyBullet physics, Blender Cycles rendering). 
Every sample can be rendered as a *tetrad* of videos that share the
same scene: 

- the original rollout,
- rollouts with an external force applied (perturbation),
- a rollout with one object removed (counterfactual), 
- and a multi-view rendering.

## Installation

```bash
git clone --recursive <this repo> && cd UATU-sim
conda create -n uatu-sim python=3.10 && conda activate uatu-sim
pip install -r requirements.txt
pip install --no-deps -e ./kubric
```

The `kubric` submodule is a fork of Kubric with GPU rendering support. On headless machines `bpy` may fail with
`libXxf86vm.so.1: cannot open shared object file`; install it with `conda install -c conda-forge xorg-libxxf86vm`
and add `$CONDA_PREFIX/lib` to `LD_LIBRARY_PATH`.

## Assets


| Asset                                                           | Source                                                                                                                                     |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| KuBasic shapes, GSO objects, HDRI backgrounds                   | `gs://kubric-public/assets` (read directly; pass local manifests with `--kubasic_assets`, `--gso_assets`, `--hdri_assets` to use a mirror) |
| Ground and block textures (4K, Poly Haven)                      | `python scripts/download_textures.py` (about 40 GB, stored in `assets/textures/`)                                                          |
| Table, Jenga block, GSO friction/restitution table | included in `assets`                                                                                                                      |
|Scanned mug in the paper | `assets/realshot`|
 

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

## License

Code: Apache-2.0. Assets keep their original licenses (Kubric assets, Poly Haven CC0, scanned mug CC BY 4.0).
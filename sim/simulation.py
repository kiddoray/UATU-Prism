"""Scene construction, simulation, perturbation and rendering for the core and OOD scenarios."""
import copy
import os
import random
import shutil
from math import radians

import bpy
import kubric as kb
import numpy as np
import pybullet as p
from kubric.renderer import Blender
from kubric.simulator import PyBullet
from mathutils import Euler, Vector

import utils
from scenarios import (ASSETS_DIR, CENTER_STATIC_REGION, FAMILIES, SCENARIOS, SLIDE_DOWN_SIZE,
                       WIDE_STATIC_REGION)

TABLE_BLEND = ASSETS_DIR / "objs" / "table.blend"
TABLE_TEXTURES = ASSETS_DIR / "objs" / "table_asset"
GROUND_FRICTION = 0.6  # used for the perturbation force floor


class SimulationPyBullet(PyBullet):
    """Resolve custom static bodies in contact records without linking them for pose updates."""

    def __init__(self, scene, scratch_dir):
        self._external_colliders = {}
        super().__init__(scene, scratch_dir)

    def register_collider(self, body_id, asset):
        self._external_colliders[body_id] = asset

    def remove_collider(self, body_id):
        self._physics_client.removeBody(body_id)
        # PyBullet can reuse this ID for a later body.
        del self._external_colliders[body_id]

    def _obj_idx_to_asset(self, idx): # private method, needs to be checked if kubric updates this method
        if idx in self._external_colliders:
            return self._external_colliders[idx]
        return super()._obj_idx_to_asset(idx)


class Simulation:
    def __init__(self, args):
        self.args = args
        self.scene, self.rng, _, self.scratch_dir = kb.setup(args)
        self.simulator = SimulationPyBullet(self.scene, self.scratch_dir)
        self.renderer = Blender(self.scene, self.scratch_dir, use_denoising=True,
                                samples_per_pixel=64, adaptive_sampling=True)
        bpy.context.scene.render.engine = "CYCLES"
        self.output_dir = os.path.join(args.output_dir, args.video_id)

        self.hdri = kb.AssetSource.from_manifest(args.hdri_assets)
        self.kubasic = kb.AssetSource.from_manifest(args.kubasic_assets)
        self.gso = kb.AssetSource.from_manifest(args.gso_assets)
        self.gso_physics = utils.load_json(args.gso_physics)
        self.textures = utils.load_json(args.texture_manifest)

        self.spec = SCENARIOS[args.scenario]
        self.family = FAMILIES[self.spec.family]
        self.num_dynamic_objects = self.rng.randint(*self.spec.num_dynamic_range) if self.spec.num_dynamic_range else 0
        random.seed(args.seed)
        np.random.seed(args.seed)

        self.metadata = {}
        self.collisions = []
        self.static_objects = []
        self.dynamic_objects = []

    # ------------------------------------------------------------ pipeline

    def run(self):
        self.object_ids, _ = self.gso.get_test_split(fraction=0.1)
        self.hdri_ids, _ = self.hdri.get_test_split(fraction=0.1)
        self.setup_background()
        self.setup_initial_camera()
        self.metadata.update({"scenario": self.args.scenario, "static_objects": [], "dynamic_objects": []})

        getattr(self, f"build_{self.args.scenario}")()
        self.frame_camera()
        if self.args.counterfactual:
            self.remove_counterfactual_object()

        # Match Kubric's Cryptomatte lookup after counterfactual removal. Both
        # object_metadata and get_instance_info copy the asset's metadata.
        asset_ids = {asset: i for i, asset in enumerate(self.scene.assets, start=1)}
        for obj in self.static_objects + self.dynamic_objects:
            label = getattr(obj, "segmentation_id", None)
            obj.metadata["segmentation_id"] = asset_ids[obj] if label is None else int(label)

        for obj in self.dynamic_objects:
            self.metadata["dynamic_objects"].append(utils.object_metadata(obj))
        for obj in self.static_objects:
            self.metadata["static_objects"].append(utils.object_metadata(obj))

        if self.args.perturbation:
            self.perturb()
        else:
            self.run_simulation(0, self.scene.frame_end + 1)
        self.metadata["frame_info"] = {
            "index_base": 0,
            "num_frames": self.scene.frame_end - self.scene.frame_start + 1,
            "frame_rate": self.scene.frame_rate,
            "simulation_frame_start": self.scene.frame_start,
            "simulation_frame_end": self.scene.frame_end,
            "initial_state_frame": 0,
        }
        self.record_trajectories()
        self.render()

    def run_simulation(self, frame_start, frame_end):
        _, collisions = self.simulator.run(frame_start=frame_start, frame_end=frame_end)
        for c in collisions:
            self.collisions.append(dict(c, frame=float(c["frame"]) + float(frame_start)))

    def record_trajectories(self):
        for meta, obj in zip(self.metadata["dynamic_objects"], self.dynamic_objects):
            meta["per_frame"] = utils.per_frame_positions(obj, self.scene)

    # ------------------------------------------------------------ background / camera

    def setup_background(self):
        hdri_id = self.rng.choice(self.hdri_ids)
        hdri = self.hdri.create(asset_id=hdri_id)
        self.metadata["hdri_id"] = hdri_id
        self.metadata["hdri_rotation"] = utils.set_world_hdri(self.renderer, hdri.filename, self.rng)

        self.metadata["background_mode"] = self.args.background_mode
        if self.args.background_mode == "dome":
            dome = self.kubasic.create(asset_id="dome", name="dome", friction=0.5, restitution=0.0,
                                       static=True, background=True)
            q = Euler((0.0, 0.0, self.metadata["hdri_rotation"]["z_radians"])).to_quaternion()
            dome.quaternion = (q.w, q.x, q.y, q.z)
            self.scene += dome
            texture_node = dome.linked_objects[self.renderer].data.materials[0].node_tree.nodes["Image Texture"]
            texture_node.image = bpy.data.images.load(hdri.filename)

        self.metadata["ground_mode"] = self.args.ground_mode
        if self.args.ground_mode == "textured":
            bpy.ops.mesh.primitive_plane_add(size=self.family.ground_size, location=(0.0, 0.0, 0.001))
            ground_bl = bpy.context.active_object
            ground_bl.name = "ground_primitive"
            self.metadata.update(utils.apply_pbr_ground_texture(
                ground_bl, self.rng, self.textures, self.args.texture_dir))

        size = self.family.ground_size
        ground = kb.Cube(name="physics_ground", scale=(size, size, 0.01), friction=0.8, restitution=0.0, static=True)
        ground.position = (0.0, 0.0, -0.005)
        self.scene.add(ground)
        ground_bl = ground.linked_objects[self.renderer]
        ground_bl.hide_render = True
        ground_bl.hide_viewport = True

    def setup_initial_camera(self):
        """Provisional camera used by the visibility checks during object placement."""
        args = self.args
        if args.scenario == "simple":
            self.scene.camera = kb.PerspectiveCamera(focal_length=args.focal_length, sensor_width=args.sensor_width,
                                                     position=(-2.0, 0.0, 0.8))
            self.scene.camera.look_at((0, 0, 0))
            return
        height = self.rng.uniform(0.7, 0.9)
        self.scene.camera = kb.PerspectiveCamera(focal_length=args.focal_length, sensor_width=args.sensor_width,
                                                 position=(-2.0, 0.0, float(height)),
                                                 euler=(radians(85), 0, radians(270)))

    def frame_camera(self, objects=None, **kwargs):
        """Final static camera framing all objects (set before counterfactual removal)."""
        objects = objects or self.static_objects + self.dynamic_objects
        scenario = self.args.scenario
        if scenario == "parabola":
            kwargs["extra_bounds"] = [self._parabolic_trajectory_bounds(obj) for obj in self.dynamic_objects]
        elif scenario in ("slide_down", "slide_slope", "slide_collide"):
            kwargs["extra_bounds"] = [(obj.metadata["platform"]["vis_min"], obj.metadata["platform"]["vis_max"])
                                      for obj in self.static_objects if "platform" in obj.metadata] or None
            kwargs.update(elevation_range=(10.0, 42.0), frame_padding=1.5 if scenario == "slide_slope" else 1.35)
        elif scenario in ("slide_linear_static", "slide_linear_slide"):
            kwargs["frame_padding"] = 1
        if self.args.background_mode == "dome":
            kwargs["elevation_range"] = (5.0, 10.0)
        cam = utils.frame_objects(self.scene, objects, self.rng, self.args.focal_length,
                                  self.args.sensor_width, **kwargs)
        self.metadata["camera_diversity"] = cam
        self.metadata["camera"] = utils.camera_metadata(self.scene.camera)
        self.metadata["camera_pose"] = {"position": list(self.scene.camera.position), "look_at": cam["look_at_point"]}

    # ------------------------------------------------------------ object helpers

    def new_gso(self, scale=None, asset_id=None):
        """GSO object with per-asset friction/restitution (not yet added to the scene)."""
        if asset_id is None:
            asset_id = self.rng.choice(self.object_ids)
        obj = self.gso.create(asset_id=asset_id)
        if scale is not None:
            obj.scale = scale
            obj.metadata["scale"] = scale
        rec = self.gso_physics[asset_id]
        obj.friction = rec["friction"]
        obj.restitution = rec["restitution"]
        obj.metadata["physics"] = rec
        return obj

    def new_kubasic(self, name, size_range, color_label=None, color=None):
        """Glossy KuBasic shape (not yet added to the scene); samples a color when none is given."""
        shape = self.rng.choice(self.family.kubasic_shapes)
        size = float(self.rng.uniform(*size_range))
        if color is None:
            color_label, color = kb.randomness.sample_color("uniform_hue", self.rng)
        obj = self.kubasic.create(asset_id=shape, scale=size, name=f"{color_label} {name} {shape}", static=False)
        utils.apply_glossy_material(obj, self.rng, color, color_label)
        obj.metadata = {"shape": shape, "size": size, "material": "textured", "color": color_label,
                        "color_rgb": [color.r, color.g, color.b], "is_dynamic": True}
        return obj

    def randomize_physics(self, obj, friction_range, restitution_range):
        obj.friction = float(self.rng.uniform(*friction_range))
        obj.restitution = float(self.rng.uniform(*restitution_range))

    def enable_ccd(self, obj):
        self.simulator._physics_client.changeDynamics(obj.linked_objects[self.simulator], -1,
                                                      ccdSweptSphereRadius=0.05)

    def rest_on_ground(self, obj, clearance=1e-3):
        obj.position = (obj.position[0], obj.position[1], utils.height_from_center(obj) + clearance)

    def aim_at_static(self, objs, speed_range):
        """Re-aim planar velocities at the first static object, or make two objects approach each other."""
        if self.static_objects and objs:
            static = self.static_objects[0]
            for obj in objs:
                direction = np.array(static.position) - np.array(obj.position)
                dist = np.linalg.norm(direction[:2])
                if dist > 1e-6:
                    speed = float(self.rng.uniform(*speed_range))
                    obj.velocity = (float(speed * direction[0] / dist), float(speed * direction[1] / dist), 0.0)
        elif not self.static_objects and len(objs) == 2:
            obj1, obj2 = objs
            direction = np.array(obj2.position) - np.array(obj1.position)
            dist = np.linalg.norm(direction[:2])
            if dist > 1e-6:
                speed1 = float(self.rng.uniform(*speed_range))
                speed2 = float(self.rng.uniform(*speed_range))
                obj1.velocity = (float(speed1 * direction[0] / dist), float(speed1 * direction[1] / dist), 0.0)
                obj2.velocity = (float(-speed2 * direction[0] / dist), float(-speed2 * direction[1] / dist), 0.0)

    def place_center_static_objects(self, n_objects, scale=None, region=WIDE_STATIC_REGION):
        for _ in range(n_objects):
            chosen = None
            for _ in range(12):
                obj = self.new_gso(scale)
                self.scene.add(obj)
                kb.resample_while(obj, [kb.position_sampler(region), kb.rotation_sampler(axis=None)],
                                  self.simulator.check_overlap, rng=self.rng)
                self.rest_on_ground(obj)
                if utils.footprint_coverage(obj, self.scene) > 0.01:
                    chosen = obj
                    break
                self.scene.remove(obj)
            if chosen is None:
                chosen = self.new_gso()
                self.scene.add(chosen)
                kb.resample_while(chosen, [kb.position_sampler(region), kb.rotation_sampler(axis=None)],
                                  self.simulator.check_overlap, rng=self.rng)
                self.rest_on_ground(chosen)
            chosen.metadata["is_dynamic"] = False
            self.static_objects.append(chosen)

    # ------------------------------------------------------------ fall

    def build_fall(self):
        dynamic = self.place_falling_objects()
        towers = [self.place_tower_under(obj) for obj in dynamic]
        self.simulator.run(frame_start=-200, frame_end=0)
        self.dynamic_objects = []
        for obj in dynamic:
            obj = copy.deepcopy(obj)
            self.dynamic_objects.append(obj)
            self.scene.add(obj)
        for obj, tower in zip(self.dynamic_objects, towers):
            top = max(o.aabbox[1][2] for o in tower)
            if obj.aabbox[0][2] < top:
                obj.position = (obj.position[0], obj.position[1], top + abs(self.rng.normal(0.005, 0.005)))

    def place_falling_objects(self):
        """Sample poses in the drop region; objects are re-added after the towers settle."""
        objs = []
        for _ in range(self.num_dynamic_objects):
            for _ in range(10):
                obj = self.new_gso()
                self.scene.add(obj)
                kb.resample_while(obj, [kb.position_sampler(self.spec.spawn_region), kb.rotation_sampler(axis=None)],
                                  self.simulator.check_overlap, rng=self.rng)
                coverage = utils.footprint_coverage(obj, self.scene)
                self.scene.remove(obj)
                if coverage > 0.025:
                    break
            objs.append(obj)
        return objs

    def place_tower_under(self, dynamic_obj):
        tower = []
        z = 0.0
        for asset_id in self.rng.choice(self.object_ids, self.rng.randint(1, 2), replace=False):
            obj = self.new_gso(asset_id=asset_id)
            obj.scale = float(self.rng.uniform(1, 1.5))
            obj.position = (dynamic_obj.position[0], dynamic_obj.position[1],
                            z + 0.001 + utils.height_from_center(obj))
            z = obj.aabbox[1][2]
            tower.append(obj)
            self.scene.add(obj)
            self.static_objects.append(obj)
        return tower

    # ------------------------------------------------------------ throw / parabola

    def build_throw(self):
        self.place_center_static_objects(self.args.num_static)
        self.simulator.run(frame_start=-200, frame_end=0)
        self.dynamic_objects = [self.place_throw_object() for _ in range(self.args.num_objects)]

    def _sample_ring(self, r_range, z_range):
        theta = float(self.rng.uniform(0.0, 2 * np.pi))
        r = float(np.sqrt(self.rng.uniform(r_range[0] ** 2, r_range[1] ** 2)))
        return r * np.cos(theta), r * np.sin(theta), float(self.rng.uniform(*z_range))

    def place_throw_object(self, r_range=(1.0, 2.0), z_range=(0.3, 0.6), speed_range=(2.0, 4.0)):
        """Mid-air object on a ring around the origin, thrown horizontally toward the center."""
        chosen = None
        for _ in range(10):
            obj = self.new_gso()
            self.scene.add(obj)
            px, py, pz = self._sample_ring(r_range, z_range)
            obj.position = (float(px), float(py), pz)
            obj.quaternion = kb.randomness.random_rotation(rng=self.rng)
            if self.simulator.check_overlap(obj):
                self.scene.remove(obj)
                continue
            if utils.footprint_coverage(obj, self.scene) > 0.025:
                chosen = obj
                break
            self.scene.remove(obj)
        if chosen is None:
            chosen = self.new_gso()
            self.scene.add(chosen)
            px, py, pz = self._sample_ring(r_range, z_range)
            chosen.position = (float(px), float(py), pz)
            chosen.quaternion = kb.randomness.random_rotation(rng=self.rng)
        speed = float(self.rng.uniform(*speed_range))
        dist = np.sqrt(px ** 2 + py ** 2)
        chosen.velocity = (float(-speed * px / dist), float(-speed * py / dist), 0.0)
        chosen.metadata["is_dynamic"] = True
        self.enable_ccd(chosen)
        return chosen

    def build_parabola(self):
        if self.args.num_static > 0:
            self.place_center_static_objects(self.args.num_static, scale=self.rng.uniform(1.0, 2.0))
            self.simulator.run(frame_start=-200, frame_end=0)
        scale = self.rng.uniform(1.0, 2.0)
        self.dynamic_objects = [self.place_parabolic_object(scale) for _ in range(self.args.num_objects)]

    @staticmethod
    def _ballistic_velocity(start, target, launch_angle, g):
        """Velocity sending a projectile from start to target at the given launch angle."""
        start, target = np.asarray(start, float), np.asarray(target, float)
        dxy = target[:2] - start[:2]
        dx = float(np.linalg.norm(dxy))
        dz = float(target[2] - start[2])
        cos_t, tan_t = float(np.cos(launch_angle)), float(np.tan(launch_angle))
        denom = 2.0 * cos_t * cos_t * (dx * tan_t - dz)
        if denom <= 1e-6:
            launch_angle = np.radians(50.0)
            cos_t, tan_t = float(np.cos(launch_angle)), float(np.tan(launch_angle))
            denom = 2.0 * cos_t * cos_t * (dx * tan_t - dz)
        speed = float(np.sqrt(g * dx * dx / max(denom, 1e-6)))
        dir_xy = dxy / dx
        vxy, vz = speed * cos_t, speed * float(np.sin(launch_angle))
        return np.array([dir_xy[0] * vxy, dir_xy[1] * vxy, vz]), speed

    @staticmethod
    def _parabolic_trajectory_bounds(obj, g=9.81, margin=0.2):
        """AABB covering start, apex and predicted landing of a ballistic object."""
        pos, vel = np.array(obj.position, float), np.array(obj.velocity, float)
        t_apex = max(float(vel[2]) / g, 0.0)
        t_land = (float(vel[2]) + float(np.sqrt(max(vel[2] ** 2 + 2.0 * g * max(pos[2], 0.0), 0.0)))) / g
        pts = np.array([pos + vel * t + np.array([0.0, 0.0, -0.5 * g * t * t]) for t in (0.0, t_apex, t_land)])
        mn, mx = pts.min(axis=0) - margin, pts.max(axis=0) + margin
        mn[2] = max(mn[2], 0.0)
        return mn, mx

    def _parabolic_target(self, spawn_xy, obj, land_radius_range):
        """Landing point: top of the first static object if any, else the ground opposite the spawn."""
        if self.static_objects:
            static = self.static_objects[0]
            mn, mx = static.aabbox
            tz = float(mx[2]) + max(0.02, 0.5 * float(utils.height_from_center(obj)))
            return (0.5 * (float(mn[0]) + float(mx[0])), 0.5 * (float(mn[1]) + float(mx[1])), tz,
                    {"aim": "static_top", "static_asset_id": static.asset_id})
        px, py = spawn_xy
        r_land = float(self.rng.uniform(*land_radius_range))
        jitter = self.rng.uniform(-0.15, 0.15, size=2)
        dist = float(np.hypot(px, py))
        return -r_land * px / dist + float(jitter[0]), -r_land * py / dist + float(jitter[1]), 0.02, {"aim": "ground"}

    def place_parabolic_object(self, scale, r_range=(1.2, 2.2), z_range=(0.25, 0.50),
                               angle_range=(35.0, 55.0), land_radius_range=(0.8, 1.6)):
        """Launch an object on a ballistic arc aimed at the first static object's top."""
        g = abs(float(self.scene.gravity[2]))
        for _ in range(10):
            obj = self.new_gso(scale)
            self.scene.add(obj)
            if self.static_objects:
                sx, sy, _ = self.static_objects[0].position
                azimuth = float(np.arctan2(sy, sx) + np.pi)
            else:
                azimuth = float(self.rng.uniform(0.0, 2.0 * np.pi))
            r = float(np.sqrt(self.rng.uniform(r_range[0] ** 2, r_range[1] ** 2)))
            px, py = r * np.cos(azimuth), r * np.sin(azimuth)
            pz = float(self.rng.uniform(*z_range))
            if self.static_objects:
                pz = max(pz, float(self.static_objects[0].aabbox[1][2]) + 0.15)
            obj.position = (float(px), float(py), pz)
            obj.quaternion = kb.randomness.random_rotation(rng=self.rng)
            if self.simulator.check_overlap(obj):
                self.scene.remove(obj)
                continue
            tx, ty, tz, aim = self._parabolic_target((px, py), obj, land_radius_range)
            if float(np.hypot(tx - px, ty - py)) < 0.35:
                self.scene.remove(obj)
                continue
            launch_deg = float(self.rng.uniform(*angle_range))
            vel, speed = self._ballistic_velocity((px, py, pz), (tx, ty, tz), np.radians(launch_deg), g)
            if not np.isfinite(speed) or speed > 25.0:
                self.scene.remove(obj)
                continue
            break
        else:
            obj = self.new_gso(scale)
            self.scene.add(obj)
            azimuth = float(self.rng.uniform(0.0, 2.0 * np.pi))
            r = float(np.sqrt(self.rng.uniform(r_range[0] ** 2, r_range[1] ** 2)))
            px, py = r * np.cos(azimuth), r * np.sin(azimuth)
            pz = float(self.rng.uniform(*z_range))
            obj.position = (float(px), float(py), pz)
            obj.quaternion = kb.randomness.random_rotation(rng=self.rng)
            tx, ty, tz, aim = self._parabolic_target((px, py), obj, land_radius_range)
            launch_deg = 45.0
            vel, speed = self._ballistic_velocity((px, py, pz), (tx, ty, tz), np.radians(launch_deg), g)
        obj.velocity = (float(vel[0]), float(vel[1]), float(vel[2]))
        obj.metadata["is_dynamic"] = True
        obj.metadata["parabola"] = {"launch_angle_deg": launch_deg, "speed": speed,
                                    "target": [float(tx), float(ty), float(tz)], **aim}
        self.enable_ccd(obj)
        return obj

    # ------------------------------------------------------------ simple / slide

    def build_simple(self):
        if self.args.num_static > 0:
            self.place_center_static_objects(self.args.num_static, scale=self.rng.uniform(1.5, 2.0),
                                             region=CENTER_STATIC_REGION)
            self.simulator.run(frame_start=-200, frame_end=0)
        self.dynamic_objects = self.place_rolling_balls(self.args.num_objects, (1, 3))

    def build_slide(self):
        if self.args.num_static > 0:
            self.place_center_static_objects(self.args.num_static, scale=self.rng.uniform(1.5, 2.0),
                                             region=CENTER_STATIC_REGION)
            self.simulator.run(frame_start=-200, frame_end=0)
        self.dynamic_objects = self.place_sliding_objects(self.args.num_objects, self.family.slide_speed)

    def _move_toward_origin(self, obj, speed_range):
        speed = float(self.rng.uniform(*speed_range))
        dist = np.sqrt(obj.position[0] ** 2 + obj.position[1] ** 2)
        obj.velocity = (float(-speed * obj.position[0] / dist), float(-speed * obj.position[1] / dist), 0.0)

    def place_rolling_balls(self, num_objects, speed_range):
        objs = []
        for color_label, color in utils.sample_distinct_colors(num_objects, self.rng):
            size = self.rng.uniform(0.05, 0.15)
            obj = kb.Sphere(scale=[size, size, size])
            utils.apply_glossy_material(obj, self.rng, color, color_label)
            obj.friction = 0.5
            obj.restitution = 0.5
            obj.mass *= 1.2 * size ** 3
            obj.metadata.update({"material": "textured", "color": color_label,
                                 "color_rgb": [color.r, color.g, color.b]})
            self.scene.add(obj)
            kb.resample_while(obj, [kb.position_sampler(region=self.spec.spawn_region),
                                    kb.rotation_sampler(axis=[0, 0, 1])],
                              self.simulator.check_overlap, rng=self.rng)
            self.rest_on_ground(obj)
            self._move_toward_origin(obj, speed_range)
            objs.append(obj)
        self.aim_at_static(objs, (0, 2))
        return objs

    def place_sliding_objects(self, num_objects, speed_range):
        objs = []
        for color_label, color in utils.sample_distinct_colors(num_objects, self.rng):
            obj = self.new_kubasic("textured", (0.10, 0.25), color_label, color)
            self.randomize_physics(obj, (0.15, 0.40), (0.05, 0.20))
            self.scene.add(obj)
            kb.resample_while(obj, [kb.position_sampler(region=self.spec.spawn_region),
                                    kb.rotation_sampler(axis=[0, 0, 1])],
                              self.simulator.check_overlap, rng=self.rng)
            self.rest_on_ground(obj)
            self._move_toward_origin(obj, speed_range)
            objs.append(obj)
        self.aim_at_static(objs, speed_range)
        return objs

    # ------------------------------------------------------------ table scenarios

    @staticmethod
    def _blender_aabb(objs):
        corners = np.array([list(o.matrix_world @ Vector(c)) for o in objs for c in o.bound_box], dtype=float)
        return corners.min(axis=0), corners.max(axis=0)

    @staticmethod
    def _apply_transforms(obj, location=True, rotation=True, scale=True):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=location, rotation=rotation, scale=scale)

    def _import_table(self):
        """Append the table meshes (tabletop + legs), centered on the origin and standing on z=0."""
        with bpy.data.libraries.load(str(TABLE_BLEND), link=False) as (data_from, data_to):
            data_to.objects = [n for n in data_from.objects if n.lower() != "lamp"]
        meshes = [o for o in data_to.objects if o.type == "MESH"]
        for obj in meshes:
            bpy.context.scene.collection.objects.link(obj)
        for obj in meshes:
            self._apply_transforms(obj)

        # The .blend references a missing image; point every unresolved image to the table albedo.
        for img in bpy.data.images:
            fp = bpy.path.abspath(img.filepath) if img.filepath else ""
            missing = tuple(img.size) == (0, 0) or (fp and not os.path.isfile(fp))
            if missing and img.name not in ("Render Result", "Viewer Node"):
                img.filepath = str(TABLE_TEXTURES / "table_col.png")
                img.source = "FILE"
                img.reload()
        rou_img = bpy.data.images.load(str(TABLE_TEXTURES / "table_rou.png"), check_existing=True)
        for mat in bpy.data.materials:
            if not mat.use_nodes:
                continue
            tree = mat.node_tree
            principled = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if principled is None or principled.inputs["Roughness"].is_linked:
                continue
            tex = tree.nodes.new(type="ShaderNodeTexImage")
            tex.image = rou_img
            tree.links.new(tex.outputs["Color"], principled.inputs["Roughness"])

        def footprint(obj):
            mn, mx = self._blender_aabb([obj])
            return np.prod((mx - mn)[:2])

        tabletop = max(meshes, key=footprint)
        vis_min, vis_max = self._blender_aabb(meshes)
        xy_shift = -0.5 * (vis_min[:2] + vis_max[:2])
        for obj in meshes:
            obj.location.x += float(xy_shift[0])
            obj.location.y += float(xy_shift[1])
            obj.location.z += -float(vis_min[2])
            self._apply_transforms(obj, rotation=False, scale=False)
        for obj in meshes:
            if obj is not tabletop:
                obj.parent = tabletop
                obj.matrix_parent_inverse = tabletop.matrix_world.inverted()
        tabletop.name = "cube_platform_visual"
        return tabletop, meshes

    def _bind_visual(self, asset, meshes):
        """Join the visible meshes into one object named after the asset uid (for segmentation)."""
        kb_bl = asset.linked_objects[self.renderer]
        kb_bl.hide_render = True
        kb_bl.hide_viewport = True
        kb_bl.name = f"{asset.uid}_hidden"
        bpy.context.view_layer.update()
        for obj in meshes:
            mw = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = mw
        bpy.context.view_layer.update()
        for obj in meshes:
            self._apply_transforms(obj)
        vis = meshes[0]
        if len(meshes) > 1:
            bpy.ops.object.select_all(action="DESELECT")
            for obj in meshes:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = vis
            bpy.ops.object.join()
            vis = bpy.context.active_object
        vis.name = asset.uid
        asset.visual = vis

    def _static_box_collider(self, asset, half_extents, position, orientation, friction, restitution):
        """Replace the asset's PyBullet body by a static box collider."""
        client = self.simulator._physics_client
        client.removeBody(asset.linked_objects.pop(self.simulator))
        shape = client.createCollisionShape(p.GEOM_BOX, halfExtents=list(half_extents))
        body_id = client.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                                         basePosition=list(position), baseOrientation=orientation)
        client.changeDynamics(body_id, -1, lateralFriction=friction, restitution=restitution, collisionMargin=0.001)
        self.simulator.register_collider(body_id, asset)
        return int(body_id)

    def place_table(self, height_range=(0.40, 0.90), xy_range=(3.5, 5.0), friction_range=(0.15, 0.45)):
        """Raised table; the visual comes from the .blend, the collider is a box matching its top."""
        self.rng.uniform(*height_range)
        xy_long = float(self.rng.uniform(*xy_range))
        friction = float(self.rng.uniform(*friction_range))

        tabletop, meshes = self._import_table()
        vis_min, vis_max = self._blender_aabb(meshes)
        xy_scale = xy_long / max(float(max(vis_max[0] - vis_min[0], vis_max[1] - vis_min[1])), 1e-6)
        tabletop.scale = (xy_scale, xy_scale, xy_scale)
        bpy.context.view_layer.update()
        vis_min, vis_max = self._blender_aabb(meshes)
        top_mn, top_mx = self._blender_aabb([tabletop])
        half_x = 0.5 * float(top_mx[0] - top_mn[0])
        half_y = 0.5 * float(top_mx[1] - top_mn[1])
        top_height = float(top_mx[2])
        top_thickness = float(top_mx[2] - top_mn[2])
        center = [0.5 * (top_mn[0] + top_mx[0]), 0.5 * (top_mn[1] + top_mx[1]), float(top_mx[2] - 0.5 * top_thickness)]

        client = self.simulator._physics_client
        shape = client.createCollisionShape(p.GEOM_BOX, halfExtents=[half_x, half_y, max(top_thickness / 2.0, 0.02)])
        body_id = client.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                                         basePosition=[float(c) for c in center])
        client.changeDynamics(body_id, -1, lateralFriction=friction, restitution=0.0, collisionMargin=0.001)

        platform = self.kubasic.create(asset_id="cube", name="cube_platform", scale=1.0, static=True)
        platform.friction = friction
        platform.restitution = 0.0
        platform.bounds = ((-half_x, -half_y, -top_height / 2.0), (half_x, half_y, top_height / 2.0))
        platform.position = tuple(float(c) for c in center)
        self.scene.add(platform)
        self._bind_visual(platform, meshes)
        client.removeBody(platform.linked_objects.pop(self.simulator))
        self.simulator.register_collider(body_id, platform)

        platform.metadata["is_dynamic"] = False
        platform.metadata["asset_id"] = "cube_platform"
        platform.metadata["platform"] = {
            "top_height": top_height, "xy_long": xy_long, "xy_scale": xy_scale, "z_scale": xy_scale,
            "half_x": half_x, "half_y": half_y, "friction": friction, "color": "table_blend",
            "physics_body_id": int(body_id), "vis_min": [float(v) for v in vis_min],
            "vis_max": [float(v) for v in vis_max], "source": "table_blend",
        }
        self.static_objects.append(platform)
        return platform

    def remove_platform(self, platform):
        bpy.data.objects.remove(platform.visual, do_unlink=True)
        self.simulator.remove_collider(platform.metadata["platform"]["physics_body_id"])
        self.scene.remove(platform)

    def build_slide_down(self):
        platform = self.place_table()
        self.rng.choice([True, False])
        self.dynamic_objects = self.place_slide_down_objects(platform, self.args.num_objects, (1.5, 3.5))

    def build_slide_slope(self):
        platform = self.place_table()
        edge_dir = self.place_table_ramp(platform)
        self.dynamic_objects = self.place_slide_down_objects(platform, self.args.num_objects, (1.5, 3.0),
                                                             toward_dir=edge_dir)

    def _spawn_on_table(self, spawn_hx, spawn_hy, toward_dir):
        px = float(self.rng.uniform(-spawn_hx, spawn_hx))
        py = float(self.rng.uniform(-spawn_hy, spawn_hy))
        if toward_dir is not None:
            px = float(np.clip(px * 0.45 - 0.45 * spawn_hx * toward_dir[0], -spawn_hx, spawn_hx))
            py = float(np.clip(py * 0.45 - 0.45 * spawn_hy * toward_dir[1], -spawn_hy, spawn_hy))
        return px, py

    @staticmethod
    def _nearest_edge(px, py, half_x, half_y):
        edges = [(half_x - px, (1.0, 0.0)), (px + half_x, (-1.0, 0.0)),
                 (half_y - py, (0.0, 1.0)), (py + half_y, (0.0, -1.0))]
        return max(edges, key=lambda e: e[0])[1]

    def place_slide_down_objects(self, platform, num_objects, speed_range, toward_dir=None, edge_inset=0.5):
        """Objects on the table top sliding toward ``toward_dir`` (or the farthest edge)."""
        plat = platform.metadata["platform"]
        half_x, half_y, top_z = plat["half_x"], plat["half_y"], plat["top_height"]
        spawn_hx, spawn_hy = max(half_x - edge_inset, 0.05), max(half_y - edge_inset, 0.05)
        objs = []
        for color_label, color in utils.sample_distinct_colors(num_objects, self.rng):
            for _ in range(12):
                obj = self.new_kubasic("slide_down", SLIDE_DOWN_SIZE, color_label, color)
                self.randomize_physics(obj, (0.12, 0.35), (0.05, 0.20))
                px, py = self._spawn_on_table(spawn_hx, spawn_hy, toward_dir)
                self.scene.add(obj)
                obj.quaternion = kb.randomness.random_rotation(axis=(0, 0, 1), rng=self.rng)
                # PyBullet box colliders have a ~4cm contact margin; spawn above it.
                obj.position = (px, py, top_z + utils.height_from_center(obj) + 0.05)
                if self.simulator.check_overlap(obj):
                    self.scene.remove(obj)
                    continue
                dx, dy = toward_dir if toward_dir is not None else self._nearest_edge(px, py, half_x, half_y)
                break
            else:
                obj = self.new_kubasic("slide_down fallback", SLIDE_DOWN_SIZE)
                obj.friction, obj.restitution = 0.25, 0.1
                self.scene.add(obj)
                if toward_dir is not None:
                    px = float(np.clip(-0.4 * spawn_hx * toward_dir[0], -spawn_hx, spawn_hx))
                    py = float(np.clip(-0.4 * spawn_hy * toward_dir[1], -spawn_hy, spawn_hy))
                    dx, dy = toward_dir
                else:
                    px = float(self.rng.uniform(-spawn_hx * 0.5, spawn_hx * 0.5))
                    py = float(self.rng.uniform(-spawn_hy * 0.5, spawn_hy * 0.5))
                    dx, dy = 1.0, 0.0
                obj.position = (px, py, top_z + utils.height_from_center(obj) + 0.05)
            speed = float(self.rng.uniform(*speed_range))
            obj.velocity = (float(speed * dx), float(speed * dy), 0.0)
            obj.metadata["slide_down"] = {"edge_dir": [dx, dy], "speed": speed}
            objs.append(obj)
        return objs

    def _panel_material(self, blender_obj):
        """Dark wood material from the table textures, BOX-projected."""
        albedo_paths = [str(TABLE_TEXTURES / n) for n in ("table_col.png", "floor.png")]
        mat = bpy.data.materials.new(name=f"{blender_obj.name}_mat")
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        for node in list(nodes):
            nodes.remove(node)
        principled = nodes.new(type="ShaderNodeBsdfPrincipled")
        principled.inputs["Metallic"].default_value = 0.0
        principled.inputs["Roughness"].default_value = 0.6
        output = nodes.new(type="ShaderNodeOutputMaterial")
        links.new(principled.outputs["BSDF"], output.inputs["Surface"])
        tex_coord = nodes.new(type="ShaderNodeTexCoord")
        mapping = nodes.new(type="ShaderNodeMapping")
        tile = float(self.rng.uniform(2.5, 4.5))
        mapping.inputs["Scale"].default_value = (tile, tile, tile)
        links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])

        col_path = albedo_paths[int(self.rng.randint(0, len(albedo_paths)))]
        tex = nodes.new(type="ShaderNodeTexImage")
        tex.image = bpy.data.images.load(col_path, check_existing=True)
        tex.projection = "BOX"
        tex.projection_blend = 0.2
        tex.interpolation = "Smart"
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        hsv = nodes.new(type="ShaderNodeHueSaturation")
        hsv.inputs["Value"].default_value = float(self.rng.uniform(0.55, 0.78))
        hsv.inputs["Saturation"].default_value = float(self.rng.uniform(0.50, 0.80))
        links.new(tex.outputs["Color"], hsv.inputs["Color"])
        links.new(hsv.outputs["Color"], principled.inputs["Base Color"])

        rou = nodes.new(type="ShaderNodeTexImage")
        rou.image = bpy.data.images.load(str(TABLE_TEXTURES / "table_rou.png"), check_existing=True)
        rou.image.colorspace_settings.name = "Non-Color"
        rou.projection = "BOX"
        rou.projection_blend = 0.2
        rou.interpolation = "Smart"
        links.new(mapping.outputs["Vector"], rou.inputs["Vector"])
        links.new(rou.outputs["Color"], principled.inputs["Roughness"])
        blender_obj.data.materials.append(mat)
        return os.path.splitext(os.path.basename(col_path))[0]

    def add_static_box(self, name, half_extents, position, euler_xyz, friction, restitution):
        """Visible Blender box + hidden Kubric wrapper + matching PyBullet box collider."""
        euler = Euler(tuple(float(v) for v in euler_xyz), "XYZ")
        q = euler.to_quaternion()
        hx, hy, hz = (float(v) for v in half_extents)
        px, py, pz = (float(v) for v in position)

        bpy.ops.object.select_all(action="DESELECT")
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
        vis = bpy.context.active_object
        vis.name = f"{name}_visual"
        vis.scale = (2.0 * hx, 2.0 * hy, 2.0 * hz)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        vis.location = (px, py, pz)
        vis.rotation_euler = euler
        color_label = self._panel_material(vis)

        wrapper = self.kubasic.create(asset_id="cube", name=name, scale=1.0, static=True)
        wrapper.friction = float(friction)
        wrapper.restitution = float(restitution)
        wrapper.bounds = ((-hx, -hy, -hz), (hx, hy, hz))
        wrapper.position = (px, py, pz)
        wrapper.quaternion = (q.w, q.x, q.y, q.z)
        self.scene.add(wrapper)
        self._bind_visual(wrapper, [vis])
        body_id = self._static_box_collider(wrapper, (hx, hy, hz), (px, py, pz), [q.x, q.y, q.z, q.w],
                                            float(friction), float(restitution))

        vis_min, vis_max = self._blender_aabb([wrapper.visual])
        wrapper.metadata.update({"is_dynamic": False, "asset_id": name, "color": color_label})
        wrapper.metadata["platform"] = {
            "physics_body_id": body_id, "vis_min": [float(v) for v in vis_min],
            "vis_max": [float(v) for v in vis_max], "half_x": hx, "half_y": hy,
            "top_height": float(vis_max[2]), "source": name,
            "friction": float(friction), "restitution": float(restitution),
        }
        self.static_objects.append(wrapper)
        return wrapper

    def place_table_ramp(self, platform, angle_range=(22.0, 38.0), overlap=0.12):
        """Lean a plank on one table edge so objects slide off onto it; returns the downhill direction."""
        plat = platform.metadata["platform"]
        half_x, half_y, top_z = plat["half_x"], plat["half_y"], plat["top_height"]
        edges = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
        dx, dy = edges[int(self.rng.randint(0, len(edges)))]
        angle_deg = float(self.rng.uniform(*angle_range))
        angle = float(np.deg2rad(angle_deg))
        length = float(top_z / max(np.sin(angle), 1e-3))
        width = float(2.0 * (half_y if abs(dx) > 0.5 else half_x) * 0.92)
        thickness = 0.06

        downhill = np.array([dx, dy])
        high_xy = np.array([dx * half_x, dy * half_y]) - overlap * downhill
        mid_xy = high_xy + 0.5 * length * np.cos(angle) * downhill
        mid_z = top_z - 0.5 * length * np.sin(angle)
        center = (mid_xy[0] - 0.5 * thickness * np.sin(angle) * downhill[0],
                  mid_xy[1] - 0.5 * thickness * np.sin(angle) * downhill[1],
                  mid_z - 0.5 * thickness * np.cos(angle))
        ramp = self.add_static_box("table_ramp", (0.5 * width, 0.5 * length, 0.5 * thickness), center,
                                   (-angle, 0.0, float(np.arctan2(-dx, dy))),
                                   friction=float(self.rng.uniform(0.12, 0.30)), restitution=0.02)
        ramp.metadata["ramp"] = {"edge_dir": [dx, dy], "angle_deg": angle_deg, "length": length, "width": width,
                                 "overlap": overlap, "high_xy": [float(high_xy[0]), float(high_xy[1])]}
        return dx, dy

    # ------------------------------------------------------------ slide_collide

    def build_slide_collide(self):
        wall = self.place_slide_wall()
        self.dynamic_objects = self.place_slide_collide_objects(wall, self.args.num_objects, (2.0, 4.0))

    def place_slide_wall(self, distance_range=(1.6, 2.4)):
        width = float(self.rng.uniform(2.2, 3.4))
        height = float(self.rng.uniform(1.0, 1.5))
        thickness = float(self.rng.uniform(0.06, 0.10))
        wall_y = float(self.rng.uniform(*distance_range))
        friction = float(self.rng.uniform(0.08, 0.22))
        restitution = float(self.rng.uniform(0.75, 1.0))
        wall = self.add_static_box("slide_wall", (0.5 * width, 0.5 * thickness, 0.5 * height),
                                   (0.0, wall_y, 0.5 * height), (0.0, 0.0, 0.0), friction, restitution)
        wall.metadata["wall"] = {"y": wall_y, "width": width, "height": height,
                                 "thickness": thickness, "restitution": restitution}
        return wall

    def _settle_on_ground(self, obj, xy):
        """Lower collision margin and sit 5cm above the ground (PyBullet box contact margin)."""
        self.simulator._physics_client.changeDynamics(obj.linked_objects[self.simulator], -1, collisionMargin=0.001)
        obj.position = (float(xy[0]), float(xy[1]), utils.height_from_center(obj) + 0.05)

    def place_slide_collide_objects(self, wall, num_objects, speed_range):
        wall_y = wall.metadata["wall"]["y"]
        spawn_x = 0.35 * wall.metadata["wall"]["width"]
        objs = []
        for color_label, color in utils.sample_distinct_colors(num_objects, self.rng):
            for _ in range(12):
                obj = self.new_kubasic("slide_collide", (0.3, 0.6), color_label, color)
                self.randomize_physics(obj, (0.08, 0.15), (0.45, 0.90))
                px = float(self.rng.uniform(-spawn_x, spawn_x))
                py = float(wall_y - self.rng.uniform(2.5, 3.0))
                self.scene.add(obj)
                obj.quaternion = kb.randomness.random_rotation(axis=(0, 0, 1), rng=self.rng)
                self._settle_on_ground(obj, (px, py))
                if self.simulator.check_overlap(obj):
                    self.scene.remove(obj)
                    continue
                break
            else:
                obj = self.new_kubasic("slide_collide fallback", (0.3, 0.6), color_label, color)
                obj.friction, obj.restitution = 0.15, 0.7
                self.scene.add(obj)
                obj.quaternion = kb.randomness.random_rotation(axis=(0, 0, 1), rng=self.rng)
                self._settle_on_ground(obj, (0.0, wall_y - 1.8))
            speed = float(self.rng.uniform(*speed_range))
            obj.velocity = (0.0, speed, 0.0)
            obj.metadata["slide_collide"] = {"wall_y": wall_y, "speed": speed}
            objs.append(obj)
        return objs

    # ------------------------------------------------------------ slide_linear

    def place_gso_static_at(self, xy, role):
        scale = float(self.rng.uniform(1.5, 2.0))
        for _ in range(12):
            obj = self.new_gso(scale)
            self.scene.add(obj)
            obj.quaternion = kb.randomness.random_rotation(axis=(0, 0, 1), rng=self.rng)
            obj.position = (float(xy[0]), float(xy[1]), 0.55)
            if self.simulator.check_overlap(obj):
                self.scene.remove(obj)
                continue
            break
        else:
            obj = self.new_gso(scale)
            self.scene.add(obj)
        obj.position = (float(xy[0]), float(xy[1]), utils.height_from_center(obj) + 1e-3)
        obj.velocity = (0.0, 0.0, 0.0)
        obj.angular_velocity = (0.0, 0.0, 0.0)
        obj.metadata["is_dynamic"] = False
        obj.metadata["slide_linear"] = {"role": role, "xy": [float(xy[0]), float(xy[1])]}
        self.static_objects.append(obj)
        return obj

    def place_slider_at(self, xy, velocity_xy, color_label, color):
        for _ in range(12):
            obj = self.new_kubasic("slide_linear", (0.20, 0.40), color_label, color)
            self.randomize_physics(obj, (0.15, 0.40), (0.05, 0.20))
            self.scene.add(obj)
            obj.quaternion = kb.randomness.random_rotation(axis=(0, 0, 1), rng=self.rng)
            obj.position = (float(xy[0]), float(xy[1]), 0.45)
            if self.simulator.check_overlap(obj):
                self.scene.remove(obj)
                continue
            break
        else:
            obj = self.new_kubasic("slide_linear fallback", (0.20, 0.40), color_label, color)
            obj.friction, obj.restitution = 0.25, 0.1
            self.scene.add(obj)
        obj.position = (float(xy[0]), float(xy[1]), utils.height_from_center(obj) + 1e-3)
        obj.velocity = (float(velocity_xy[0]), float(velocity_xy[1]), 0.0)
        obj.metadata["slide_linear"] = {"role": "slider", "speed": float(np.linalg.norm(velocity_xy)),
                                        "xy": [float(xy[0]), float(xy[1])]}
        return obj

    def _sample_line(self):
        theta = float(self.rng.uniform(0.0, 2.0 * np.pi))
        direction = np.array([np.cos(theta), np.sin(theta)])
        origin = np.array([float(self.rng.uniform(-0.15, 0.15)), float(self.rng.uniform(-0.15, 0.15))])
        return direction, origin

    def build_slide_linear_static(self, speed_range=(3.0, 5.0)):
        """A slider hits a middle static object, which then hits a far static object on the same line."""
        direction, origin = self._sample_line()
        middle = self.place_gso_static_at(origin, "middle")
        r_mid = utils.planar_radius(middle)
        far_gap = float(self.rng.uniform(0.15, 0.35))
        far_dist = r_mid + 0.55 + far_gap
        far = self.place_gso_static_at(origin + direction * far_dist, "far")
        need = r_mid + utils.planar_radius(far) + far_gap
        if need > far_dist + 1e-4:
            far_xy = origin + direction * need
            far.position = (float(far_xy[0]), float(far_xy[1]), float(far.position[2]))
            far.metadata["slide_linear"]["xy"] = [float(far_xy[0]), float(far_xy[1])]

        self.simulator.run(frame_start=-200, frame_end=0)
        mid_xy = np.array(middle.position[:2], dtype=float)
        travel = float(self.rng.uniform(1.3, 1.9))
        slider_xy = mid_xy - direction * (utils.planar_radius(middle) + travel)
        speed = float(self.rng.uniform(*speed_range))
        color_label, color = utils.sample_distinct_colors(1, self.rng)[0]
        self.dynamic_objects = [self.place_slider_at(slider_xy, direction * speed, color_label, color)]
        self.metadata["slide_linear"] = {"line_dir": direction.tolist(), "origin": origin.tolist(),
                                         "layout": "slider_hits_middle_then_far"}

    def build_slide_linear_slide(self, speed_range=(2.0, 4.0)):
        """Two sliders approach a middle static object from opposite sides of a line."""
        direction, origin = self._sample_line()
        middle = self.place_gso_static_at(origin, "middle")
        self.simulator.run(frame_start=-200, frame_end=0)
        mid_xy = np.array(middle.position[:2], dtype=float)
        r_mid = utils.planar_radius(middle)
        travel_a = float(self.rng.uniform(1.3, 1.9))
        travel_b = float(self.rng.uniform(1.3, 1.9))
        speed_a = float(self.rng.uniform(*speed_range))
        speed_b = float(self.rng.uniform(*speed_range))
        (label_a, color_a), (label_b, color_b) = utils.sample_distinct_colors(2, self.rng)
        self.dynamic_objects = [
            self.place_slider_at(mid_xy - direction * (r_mid + travel_a), direction * speed_a, label_a, color_a),
            self.place_slider_at(mid_xy + direction * (r_mid + travel_b), -direction * speed_b, label_b, color_b),
        ]
        self.metadata["slide_linear"] = {"line_dir": direction.tolist(), "origin": origin.tolist(),
                                         "layout": "two_sliders_toward_middle"}

    # ------------------------------------------------------------ counterfactual

    def remove_counterfactual_object(self):
        """Remove one object so the clip pairs with its factual version (same seed, same camera)."""
        scenario = self.args.scenario
        if scenario in ("slide_linear_static", "slide_linear_slide"):
            self.scene.remove(self.static_objects.pop(0))
        elif scenario in ("throw", "parabola", "fall"):
            if self.static_objects:
                self.scene.remove(self.static_objects.pop(-1 if scenario == "fall" else 0))
        elif self.static_objects:
            obj = self.static_objects.pop(-1)
            if scenario in ("slide_down", "slide_slope", "slide_collide"):
                self.remove_platform(obj)
            else:
                self.scene.remove(obj)
        elif len(self.dynamic_objects) >= 2:
            self.scene.remove(self.dynamic_objects.pop(-1))

    # ------------------------------------------------------------ perturbation

    def perturbation_targets(self):
        if self.args.perturb_object_index >= 0:
            return [self.dynamic_objects[self.args.perturb_object_index]]
        return list(self.dynamic_objects)

    def num_perturbation_frames(self):
        return self.args.num_perturbs if self.args.num_perturbs > 0 else self.rng.randint(1, 4)

    def _unit_dir_orthogonal_to_velocity(self, obj, rng):
        v = np.asarray(obj.velocity, dtype=float).reshape(3)
        speed = float(np.linalg.norm(v))
        if speed < 1e-6:
            d = np.asarray(rng.normal(size=3), dtype=float)
            return d / float(np.linalg.norm(d))
        v_hat = v / speed
        u = np.asarray(rng.normal(size=3), dtype=float)
        u = u - float(np.dot(u, v_hat)) * v_hat
        return u / float(np.linalg.norm(u))

    def body_mass(self, obj):
        return float(self.simulator._physics_client.getDynamicsInfo(obj.linked_objects[self.simulator], -1)[0])

    def sample_force(self, obj, num_frames, rng):
        """F = m * a for a target speed reached after num_frames.

        Throw/parabola push in a random direction orthogonal to the velocity; others push in a random
        horizontal direction, with a floor that overcomes ground friction.
        """
        target_speed = float(rng.uniform(self.args.perturb_target_speed_min, self.args.perturb_target_speed_max))
        acceleration = target_speed / max(num_frames / float(self.args.frame_rate), 1e-6)
        mass = self.body_mass(obj)
        if self.args.scenario in ("parabola", "throw"):
            direction = self._unit_dir_orthogonal_to_velocity(obj, rng)
            dir_mode = "velocity_orthogonal_3d"
            magnitude = mass * acceleration
        else:
            theta = float(rng.uniform(0.0, 2 * np.pi))
            direction = np.array([np.cos(theta), np.sin(theta), 0.0])
            dir_mode = "random_xy"
            magnitude = max(mass * acceleration, GROUND_FRICTION * mass * abs(float(self.scene.gravity[2])) * 1.1)
        force = tuple(float(magnitude * d) for d in direction)
        return force, {"force_dir_mode": dir_mode, "target_speed": target_speed,
                       "mass": mass, "acceleration": acceleration}

    def object_info(self, obj):
        return {}

    def perturb(self):
        args = self.args
        start = self.rng.randint(args.perturb_start_min, args.perturb_start_max)
        self.run_simulation(0, start)
        num_frames = self.num_perturbation_frames()
        targets = self.perturbation_targets()
        force_rng = np.random.RandomState(int(args.seed) + 1000003 + args.perturb_variant * 999983)

        records, forces = [], []
        for idx, obj in enumerate(targets):
            force, force_info = self.sample_force(obj, num_frames, force_rng)
            with obj.at_frame(start):
                pos = tuple(obj.position)
            records.append({
                "object_index": idx,
                "object_asset_id": getattr(obj, "asset_id", "unknown"),
                "object_id": obj.linked_objects[self.simulator],
                "segmentation_id": obj.metadata["segmentation_id"],
                **self.object_info(obj),
                "simulation_start_frame": start,
                "force": list(force),
                **force_info,
                "num_frames": num_frames,
                "perturb_variant": args.perturb_variant,
                "object_position": list(pos),
            })
            forces.append((obj, force))

        client = self.simulator._physics_client
        current = start
        for _ in range(num_frames):
            for obj, force in forces:
                client.applyExternalForce(objectUniqueId=obj.linked_objects[self.simulator], linkIndex=-1,
                                          forceObj=force, posObj=tuple(float(v) for v in obj.position),
                                          flags=p.WORLD_FRAME)
            self.run_simulation(current, current + 1)
            current += 1
        self.run_simulation(current, self.scene.frame_end + 1)

        # A push from simulation frame s to s + 1 first appears at s + 1.
        # Clip the video slice while retaining the full simulation interval.
        reference = start - self.scene.frame_start
        count = self.scene.frame_end - self.scene.frame_start + 1
        for rec in records:
            rec["simulation_end_frame"] = current
            rec["reference_frame"] = reference if 0 <= reference < count else None
            rec["start_frame"] = min(count, max(0, reference + 1))
            rec["end_frame"] = min(count, max(0, current + 1 - self.scene.frame_start))
        if args.perturb_object_index >= 0:
            del records[0]["object_index"]
            self.metadata["perturbation"] = records[0]
        else:
            self.metadata["perturbation"] = records

    # ------------------------------------------------------------ rendering

    def collision_events(self, assets):
        index = {id(a): i for i, a in reversed(list(enumerate(assets)))}
        best = {}
        for c in self.collisions:
            frame = int(round(c["frame"]))
            if not self.scene.frame_start <= frame <= self.scene.frame_end:
                continue
            i, j = index.get(id(c["instances"][0]), -1), index.get(id(c["instances"][1]), -1)
            if i == -1 or j == -1:
                continue
            key = (frame, i, j)
            if key not in best or c["force"] > best[key]["force"]:
                best[key] = {"instances": (i, j), "contact_normal": c["contact_normal"],
                             "frame": frame - self.scene.frame_start, "simulation_frame": frame,
                             "force": c["force"], "position": c["position"],
                             "image_position": self.scene.camera.project_point(c["position"], frame=frame)[:2]}
        return sorted(best.values(), key=lambda e: e["frame"])

    def metadata_for_view(self):
        """Project shared world trajectories with the active camera, keeping view annotations isolated."""
        meta = copy.deepcopy(self.metadata)
        camera = self.scene.camera
        for obj in meta["static_objects"] + meta["dynamic_objects"]:
            if "per_frame" in obj:
                trajectory = obj["per_frame"]
                trajectory["image_positions"] = [
                    camera.project_point(pos, frame=frame)[:2].tolist()
                    for frame, pos in enumerate(trajectory["positions"], start=self.scene.frame_start)
                ]

        perturbations = meta.get("perturbation", [])
        if isinstance(perturbations, dict):
            perturbations = [perturbations]
        for record in perturbations:
            record["object_image_position"] = camera.project_point(
                record["object_position"], frame=record["simulation_start_frame"]
            )[:2].tolist()
        return meta

    def render(self):
        args = self.args
        self.metadata["frame_compress"] = "npz"
        bpy.context.scene.render.threads_mode = "FIXED"
        bpy.context.scene.render.threads = args.num_threads

        outputs = {"segmentation": (args.disable_segmentation, np.uint16), "depth": (args.disable_depth, np.float16),
                   "normal": (args.disable_normal, np.uint16), "forward_flow": (args.disable_flow, np.float16)}
        layers = ["rgba"] + [name for name, (disabled, _) in outputs.items() if not disabled]

        sim_assets = self.static_objects + self.dynamic_objects
        views = utils.views_around_anchor(self.scene.camera.position,
                                          self.metadata["camera_diversity"]["look_at_point"], args.num_views)
        for vidx, view in enumerate(views, start=1):
            self.scene.camera.position = view["position"]
            self.scene.camera.look_at(view["look_at"])
            view_dir = self.output_dir if args.num_views == 1 else os.path.join(self.output_dir, f"view_{vidx:02d}")
            os.makedirs(view_dir, exist_ok=True)

            meta = self.metadata_for_view()
            meta["camera"] = utils.camera_metadata(self.scene.camera)
            meta["camera_view_index"] = vidx
            meta["camera_pose"] = {"position": list(self.scene.camera.position), "look_at": list(view["look_at"])}
            if view.get("is_anchor"):
                meta["camera_pose"]["is_anchor"] = True
            meta["instances"] = kb.get_instance_info(self.scene, assets_subset=sim_assets)
            meta["events"] = {"collisions": self.collision_events(sim_assets)}
            utils.write_json(os.path.join(view_dir, "metadata.json"), meta)

            data = self.renderer.render(return_layers=layers)
            for i in range(data["rgba"].shape[0]):
                for name in layers[1:]:
                    utils.save_frame(view_dir, name, i, data[name][i].astype(outputs[name][1]))
            utils.save_video(data["rgba"], os.path.join(view_dir, "rgba.mp4"), args.frame_rate)
        shutil.rmtree(self.scratch_dir)

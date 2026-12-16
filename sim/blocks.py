"""Jenga tower, jenga_collide and domino chain scenarios."""
import copy
import logging
import os

import bpy
import kubric as kb
import numpy as np
from mathutils import Quaternion, Vector

import utils
from scenarios import ASSETS_DIR
from simulation import GROUND_FRICTION, Simulation

BLOCK_URDF = ASSETS_DIR / "objs" / "jenga_block.urdf"
BLOCK_OBJ = ASSETS_DIR / "objs" / "jenga_block.obj"
BLOCK_FRICTION = 0.6
BLOCK_RESTITUTION = 0.0
BLOCK_MASS = 0.5
# Native mesh / URDF box size; the Jenga layout spacing below does not rescale the mesh.
BLOCK_NATIVE_SIZE = np.array([0.45, 0.15, 0.09])
JENGA_BLOCK_SIZE = np.array([0.25, 0.15, 0.09])
JENGA_LAYER_BLOCKS = 2
DOMINO_HEIGHT = BLOCK_NATIVE_SIZE[0]

# Tower stability check after a short settle run.
STABILITY_ATTEMPTS = 4
STABILITY_DISPLACEMENT = 0.05
STABILITY_VELOCITY = 0.9
STABILITY_ANGULAR_VELOCITY = 0.2
STABILITY_TAIL_FRAMES = 12
MISSING_BLOCK_PROBABILITY = 0.1
FORCE_LAYER_BIAS = 0.5


def scene_bounds(objects):
    return np.min([o.aabbox[0] for o in objects], axis=0), np.max([o.aabbox[1] for o in objects], axis=0)


class BlocksSimulation(Simulation):
    def __init__(self, args):
        super().__init__(args)
        self.layer_count = 0
        self.materials = {}

    # ------------------------------------------------------------ blocks

    def select_wood_texture(self):
        entry = self.rng.choice(self.textures["wood"])
        maps = utils.texture_paths(self.args.texture_dir, entry)
        self.metadata["jenga_texture_selection"] = entry["id"]
        return {k: bpy.data.images.load(v, check_existing=True) for k, v in maps.items() if v}

    def wood_material(self, key, images):
        if key in self.materials:
            return self.materials[key]
        mat = bpy.data.materials.new(name="Jenga_Wood_Material")
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        nodes.clear()
        principled = nodes.new(type="ShaderNodeBsdfPrincipled")
        principled.inputs["Specular"].default_value = 0.35
        principled.inputs["Roughness"].default_value = 0.45
        output = nodes.new(type="ShaderNodeOutputMaterial")
        links.new(principled.outputs["BSDF"], output.inputs["Surface"])
        tex_coord = nodes.new(type="ShaderNodeTexCoord")
        mapping = nodes.new(type="ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (4.0, 1.5, 2.0)
        links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

        if "diffuse" in images:
            tex = nodes.new(type="ShaderNodeTexImage")
            tex.image = images["diffuse"]
            tex.interpolation = "Smart"
            tex.extension = "REPEAT"
            links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            links.new(tex.outputs["Color"], principled.inputs["Base Color"])
        else:
            principled.inputs["Base Color"].default_value = (0.59, 0.38, 0.22, 1.0)
        if "normal" in images:
            tex = nodes.new(type="ShaderNodeTexImage")
            tex.image = images["normal"]
            tex.image.colorspace_settings.name = "Non-Color"
            tex.extension = "REPEAT"
            normal_map = nodes.new(type="ShaderNodeNormalMap")
            links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            links.new(tex.outputs["Color"], normal_map.inputs["Color"])
            links.new(normal_map.outputs["Normal"], principled.inputs["Normal"])
        if "roughness" in images:
            tex = nodes.new(type="ShaderNodeTexImage")
            tex.image = images["roughness"]
            tex.image.colorspace_settings.name = "Non-Color"
            tex.extension = "REPEAT"
            links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            links.new(tex.outputs["Color"], principled.inputs["Roughness"])
        self.materials[key] = mat
        return mat

    def add_block(self, name, position, quaternion, images, block_metadata):
        block = kb.FileBasedObject(name=name, simulation_filename=str(BLOCK_URDF), render_filename=str(BLOCK_OBJ),
                                   scale=1.0, position=tuple(position), quaternion=tuple(quaternion),
                                   mass=BLOCK_MASS, friction=BLOCK_FRICTION, restitution=BLOCK_RESTITUTION,
                                   static=False)
        self.scene += block
        self.simulator._physics_client.changeDynamics(block.linked_objects[self.simulator], -1, collisionMargin=0.0)
        mat = self.wood_material(f"jenga_wood_material_{name}", images)
        blender_obj = block.linked_objects[self.renderer]
        if blender_obj.material_slots:
            blender_obj.material_slots[0].material = mat
        else:
            blender_obj.data.materials.append(mat)
        blender_obj.active_material = mat
        block.velocity = [0.0, 0.0, 0.0]
        block.angular_velocity = [0.0, 0.0, 0.0]
        block.metadata.update(block_metadata)
        return block

    # ------------------------------------------------------------ jenga

    def build_jenga_tower(self, jitter, missing_prob):
        args = self.args
        layer_count = int(self.rng.randint(args.min_layers, args.max_layers + 1))
        block_height = JENGA_BLOCK_SIZE[2] + 0.0005
        base_center = np.array([0.0, 0.0, block_height / 2.0 + 0.0005])
        spacing = JENGA_BLOCK_SIZE[1] + 0.00075
        images = self.select_wood_texture()

        blocks, layout, orientations, counts = [], [], [], []
        total_missing = 0
        for layer in range(layer_count):
            axis = layer % 2
            orientations.append("x" if axis == 0 else "y")
            layer_center = base_center.copy()
            layer_center[2] += layer * block_height
            present = [True] * JENGA_LAYER_BLOCKS
            if layer not in (0, layer_count - 1):
                for idx in range(JENGA_LAYER_BLOCKS):
                    if self.rng.uniform() < missing_prob:
                        present[idx] = False
            if not any(present):
                present[JENGA_LAYER_BLOCKS // 2] = True

            created = 0
            for slot in range(JENGA_LAYER_BLOCKS):
                if not present[slot]:
                    total_missing += 1
                    layout.append({"name": None, "layer": layer, "index": slot, "orientation_axis": axis,
                                   "present": False})
                    continue
                angle = 0.0 if axis == 0 else np.pi / 2.0
                quat = Quaternion((0.0, 0.0, 1.0), angle)
                offset = Vector((0.0, (slot - (JENGA_LAYER_BLOCKS - 1) / 2.0) * spacing, 0.0))
                jitter_local = Vector((self.rng.uniform(-jitter, jitter), self.rng.uniform(-jitter, jitter),
                                       self.rng.uniform(-jitter, jitter)))
                position = layer_center + np.array(quat @ offset) + np.array(quat @ jitter_local)
                if layer > 0 and position[2] < layer_center[2]:
                    position[2] = layer_center[2]
                bottom = position[2] - JENGA_BLOCK_SIZE[2] / 2.0
                if bottom < 0.0:
                    position[2] += abs(bottom) + 1e-4
                block = self.add_block(f"jenga_block_{layer:02d}_{slot}", position, quat[:], images, {
                    "layer_index": layer, "block_index": slot, "orientation_axis": axis,
                    "orientation_angle_deg": float(np.degrees(angle)),
                    "initial_position": [float(x) for x in position], "initial_quaternion": list(quat[:]),
                })
                blocks.append(block)
                created += 1
                layout.append({"name": block.name, "layer": layer, "index": slot, "orientation_axis": axis,
                               "orientation_angle_deg": float(np.degrees(angle)), "present": True})
            counts.append(created)

        self.metadata.update({
            "simulation_type": "jenga_perturbation",
            "jenga_layer_count": layer_count,
            "jenga_blocks_total": len(blocks),
            "jenga_layer_block_counts": counts,
            "jenga_layer_orientations": orientations,
            "jenga_missing_block_probability": missing_prob,
            "jenga_missing_blocks": total_missing,
            "jenga_tower_layout": layout,
            "jenga_base_height": float(base_center[2] - block_height / 2.0),
        })
        return blocks, layer_count

    def tower_stability(self, blocks, animation):
        max_disp = max_vel = max_ang = 0.0
        unstable = False
        for block in blocks:
            data = animation[block]
            positions = np.asarray(data["position"], dtype=float)
            disp = float(np.linalg.norm(positions[-1] - positions[0]))
            vel = float(np.max(np.linalg.norm(np.asarray(data["velocity"]), axis=1)[-STABILITY_TAIL_FRAMES:]))
            ang = float(np.max(np.linalg.norm(np.asarray(data["angular_velocity"]), axis=1)[-STABILITY_TAIL_FRAMES:]))
            max_disp, max_vel, max_ang = max(max_disp, disp), max(max_vel, vel), max(max_ang, ang)
            unstable |= disp > STABILITY_DISPLACEMENT or vel > STABILITY_VELOCITY or ang > STABILITY_ANGULAR_VELOCITY
        metrics = {"max_displacement": max_disp, "max_velocity": max_vel, "max_angular_velocity": max_ang}
        self.metadata["tower_stability_metrics"] = metrics
        return not unstable, metrics

    def build_stable_jenga_tower(self):
        """Rebuild (with less jitter and fewer missing blocks) until the tower survives a short settle run."""
        jitter, missing_prob = 0.0, MISSING_BLOCK_PROBABILITY
        self.metadata["tower_stability_thresholds"] = {
            "displacement": STABILITY_DISPLACEMENT, "velocity": STABILITY_VELOCITY,
            "angular_velocity": STABILITY_ANGULAR_VELOCITY, "tail_frames": STABILITY_TAIL_FRAMES,
        }
        log, blocks = [], []
        for attempt in range(STABILITY_ATTEMPTS):
            for block in blocks:
                self.scene.remove(block)
            blocks, layer_count = self.build_jenga_tower(jitter, missing_prob)
            animation, _ = self.simulator.run(frame_start=-10, frame_end=0)
            stable, metrics = self.tower_stability(blocks, animation)
            log.append({"attempt": attempt + 1, "horizontal_jitter": jitter, "vertical_jitter": jitter,
                        "missing_block_probability": missing_prob, "stable": stable, "metrics": metrics})
            if stable:
                self.metadata["tower_build_attempts"] = attempt + 1
                for block in blocks:
                    data = animation[block]
                    block.position = tuple(float(x) for x in data["position"][-1])
                    block.quaternion = tuple(float(x) for x in data["quaternion"][-1])
                    block.velocity = [0.0, 0.0, 0.0]
                    block.angular_velocity = [0.0, 0.0, 0.0]
                    block.metadata["initial_position"] = list(block.position)
                    block.metadata["initial_quaternion"] = list(block.quaternion)
                    self.simulator._physics_client.resetBaseVelocity(block.linked_objects[self.simulator],
                                                                    (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
                self.metadata["tower_build_attempt_log"] = log
                self.metadata["jenga_horizontal_jitter_used"] = jitter
                self.metadata["jenga_vertical_jitter_used"] = jitter
                self.layer_count = layer_count
                self.static_objects = blocks
                return
            jitter = max(jitter * 0.6, 5e-5)
            missing_prob = missing_prob * 0.5
        raise RuntimeError("unable to build a stable Jenga tower")

    def build_jenga(self):
        self.build_stable_jenga_tower()
        self.setup_blocks_camera(self.static_objects)

    def build_jenga_collide(self):
        self.build_stable_jenga_tower()
        self.dynamic_objects = self.place_jenga_collide_objects(self.args.num_objects, (3.0, 5.0))
        self.setup_blocks_camera(self.static_objects + self.dynamic_objects, extra_xy_padding=1.0,
                                 visibility_margin=0.12)
        self.metadata["simulation_type"] = "jenga_collide"

    def _launch_toward(self, obj, px, py, aim_x, aim_y, speed_range):
        speed = float(self.rng.uniform(*speed_range))
        dist = float(np.hypot(aim_x - px, aim_y - py))
        obj.velocity = (float(speed * (aim_x - px) / dist), float(speed * (aim_y - py) / dist), 0.0)
        obj.angular_velocity = (0.0, 0.0, 0.0)
        return speed

    def place_jenga_collide_objects(self, num_objects, speed_range):
        """KuBasic objects on the ground sliding into the tower."""
        tower_min, tower_max = scene_bounds(self.static_objects)
        tower_r = float(np.max(np.abs(np.stack([tower_min[:2], tower_max[:2]]))))
        objs = []
        for color_label, color in utils.sample_distinct_colors(num_objects, self.rng):
            for _ in range(10):
                obj = self.new_kubasic("jenga_collide", (0.3, 0.6), color_label, color)
                self.randomize_physics(obj, (0.15, 0.40), (0.05, 0.20))
                obj.mass = float(self.rng.uniform(2.0, 3.0))
                self.scene.add(obj)
                min_r = tower_r + obj.metadata["size"] + 1.2
                theta = float(self.rng.uniform(0.0, 2.0 * np.pi))
                r = float(np.sqrt(self.rng.uniform(min_r ** 2, (min_r + 2.4) ** 2)))
                px, py = r * np.cos(theta), r * np.sin(theta)
                obj.quaternion = kb.randomness.random_rotation(axis=[0, 0, 1], rng=self.rng)
                obj.position = (float(px), float(py), float(utils.height_from_center(obj) + 1e-3))
                if self.simulator.check_overlap(obj):
                    self.scene.remove(obj)
                    continue
                aim_x = float(self.rng.uniform(tower_min[0], tower_max[0]))
                aim_y = float(self.rng.uniform(tower_min[1], tower_max[1]))
                break
            else:
                obj = self.new_kubasic("jenga_collide fallback", (0.3, 0.6), color_label, color)
                obj.friction, obj.restitution, obj.mass = 0.25, 0.1, 2.0
                self.scene.add(obj)
                r = tower_r + obj.metadata["size"] + 2
                theta = float(self.rng.uniform(0.0, 2.0 * np.pi))
                px, py = r * np.cos(theta), r * np.sin(theta)
                obj.quaternion = kb.randomness.random_rotation(axis=[0, 0, 1], rng=self.rng)
                obj.position = (float(px), float(py), float(utils.height_from_center(obj) + 1e-3))
                aim_x = float(tower_min[0] + tower_max[0]) * 0.5
                aim_y = float(tower_min[1] + tower_max[1]) * 0.5
            speed = self._launch_toward(obj, px, py, aim_x, aim_y, speed_range)
            obj.metadata["jenga_collide"] = {"spawn_radius": r, "aim_xy": [aim_x, aim_y], "speed": speed}
            objs.append(obj)
        return objs

    # ------------------------------------------------------------ domino

    def build_domino(self):
        args = self.args
        count = int(self.rng.randint(args.min_control_points, args.max_control_points + 1))
        n = max(4, count)
        control_points = np.stack([np.linspace(-3, 3, n), 1.5 * np.sin(np.linspace(0, 2 * np.pi, n))], axis=1)
        curve = catmull_rom(control_points, num_samples=count * 20)
        chain = arc_length_sample(curve, args.domino_min_spacing, args.domino_max_spacing)
        images = self.select_wood_texture()

        blocks, layout = [], []
        for idx, xy in enumerate(chain):
            tangent = chain[idx + 1] - xy if idx < len(chain) - 1 else xy - chain[idx - 1]
            tangent = tangent / max(np.linalg.norm(tangent), 1e-6)
            # Stand the block on its end: long axis vertical, thin side facing the chain direction.
            quat = Quaternion((0.0, 0.0, 1.0), np.arctan2(tangent[1], tangent[0])) @ Quaternion((0.0, 1.0, 0.0), np.pi / 2.0)
            position = np.array([xy[0], xy[1], DOMINO_HEIGHT / 2.0 + 0.001])
            block = self.add_block(f"domino_block_{idx:03d}", position, quat[:], images, {
                "chain_index": idx, "control_point_pattern": "s_curve",
                "initial_position": [float(x) for x in position], "initial_quaternion": list(quat[:]),
            })
            blocks.append(block)
            layout.append({"name": block.name, "chain_index": idx, "position_xy": [float(xy[0]), float(xy[1])]})
        self.metadata.update({
            "simulation_type": "domino_perturbation",
            "domino_count": len(blocks),
            "domino_control_points": control_points.tolist(),
            "domino_pattern": "s_curve",
            "domino_chain_layout": layout,
        })
        self.static_objects = blocks
        # Keep the original target even if removal shifts the list indices.
        self.domino_target = blocks[args.perturb_object_index]
        self.setup_blocks_camera(blocks)

    # ------------------------------------------------------------ camera

    def frame_camera(self):
        pass

    def setup_blocks_camera(self, objects, extra_xy_padding=0.0, visibility_margin=0.02):
        args = self.args
        scene_min, scene_max = scene_bounds(objects)
        look_at = (scene_min + scene_max) / 2.0
        width, height = self.scene.resolution
        h_fov = 2 * np.arctan(args.sensor_width / (2 * args.focal_length))
        v_fov = 2 * np.arctan((args.sensor_width / (width / height)) / (2 * args.focal_length))
        extent = scene_max - scene_min
        h_extent = max(extent[0], extent[1], float(np.linalg.norm(extent[:2])) * 0.85, 0.5) * 1.45 + extra_xy_padding
        v_extent = max(extent[2], DOMINO_HEIGHT, 0.5) * 1.6
        distance = max(h_extent / (2 * np.tan(h_fov / 2)), v_extent / (2 * np.tan(v_fov / 2)), 2.0)
        distance *= float(self.rng.uniform(1.0, 1.15))
        elevation = float(self.rng.uniform(15.0, 40.0))
        azimuth = float(self.rng.uniform(-120.0, -60.0))
        el, az = np.radians(elevation), np.radians(azimuth)
        offset = np.array([distance * np.cos(el) * np.sin(az), -distance * np.cos(el) * np.cos(az),
                           distance * np.sin(el)])

        self.scene.camera = kb.PerspectiveCamera(focal_length=args.focal_length, sensor_width=args.sensor_width,
                                                 position=tuple((look_at + offset).tolist()))
        self.scene.camera.look_at(tuple(look_at.tolist()))

        def all_visible():
            return all(utils.fully_visible(o, self.scene, margin=visibility_margin) for o in objects)

        steps = 0
        while steps < 80 and not all_visible():
            view_dir = np.array(self.scene.camera.position) - look_at
            view_dir /= np.linalg.norm(view_dir)
            self.scene.camera.position = tuple((np.array(self.scene.camera.position) + view_dir * 0.2).tolist())
            self.scene.camera.look_at(tuple(look_at.tolist()))
            steps += 1
        self.metadata["camera_diversity"] = {
            "composition_style": "center",
            "elevation_degrees": elevation,
            "azimuth_degrees": azimuth,
            "distance": float(np.linalg.norm(np.array(self.scene.camera.position) - look_at)),
            "look_at_point": look_at.tolist(),
            "scene_center": look_at.tolist(),
            "scene_extent": extent.tolist(),
            "horizontal_fov_degrees": float(np.degrees(h_fov)),
            "vertical_fov_degrees": float(np.degrees(v_fov)),
            "dolly_steps": steps,
            "all_objects_visible_frame1": all_visible(),
        }

    # ------------------------------------------------------------ counterfactual

    def remove_counterfactual_object(self):
        if self.args.scenario == "domino":
            choices = [i for i, block in enumerate(self.static_objects[:-1]) if block is not self.domino_target]
            # Preserve the removal draw without advancing the shared push timing RNG.
            removed = copy.deepcopy(self.rng).choice(choices)
            self.scene.remove(self.static_objects.pop(removed))
        elif self.args.scenario == "jenga_collide":
            n_remove = int(self.rng.randint(1, self.layer_count))
            first_removed = self.layer_count - n_remove
            kept = []
            for block in self.static_objects:
                if block.metadata["layer_index"] >= first_removed:
                    self.scene.remove(block)
                else:
                    kept.append(block)
            self.metadata["counterfactual_jenga"] = {
                "removed_top_layers": n_remove,
                "removed_layer_indices": list(range(first_removed, self.layer_count)),
                "blocks_removed": len(self.static_objects) - len(kept),
                "layers_remaining": self.layer_count - n_remove,
            }
            self.static_objects = kept

    # ------------------------------------------------------------ perturbation

    def num_perturbation_frames(self):
        if self.args.scenario == "jenga":
            return int(self.rng.randint(self.args.jenga_perturb_min_frames, self.args.jenga_perturb_min_frames + 3))
        return int(self.rng.randint(1, 4))

    def perturbation_targets(self):
        if self.args.scenario == "jenga":
            return [self.select_jenga_block()]
        if self.args.scenario == "domino":
            return [self.domino_target]
        return [self.dynamic_objects[self.args.perturb_object_index]]

    def select_jenga_block(self):
        """Visible block from an inner layer, biased toward the middle of the tower."""
        candidates = [b for b in self.static_objects if 0 < b.metadata["layer_index"] < self.layer_count - 1]
        candidates = candidates or list(self.static_objects)
        visible = [b for b in candidates if utils.fully_visible(b, self.scene)]
        candidates = visible or candidates
        layers = np.array([b.metadata["layer_index"] for b in candidates], dtype=float)
        indices = np.arange(len(candidates))
        if self.layer_count > 1:
            center = (self.layer_count - 1) / 2.0
            proximity = np.clip(1.0 - np.abs(layers - center) / max(center, 1e-6), 0.0, 1.0)
            weights = (1.0 - FORCE_LAYER_BIAS) + FORCE_LAYER_BIAS * proximity
            return candidates[int(self.rng.choice(indices, p=weights / weights.sum()))]
        return candidates[int(self.rng.choice(indices))]

    def domino_direction(self, obj):
        # Aim along the original chain even when the next domino was removed.
        layout = self.metadata["domino_chain_layout"]
        index = obj.metadata["chain_index"]
        if index + 1 >= len(layout):
            return None
        delta = np.subtract(layout[index + 1]["position_xy"], layout[index]["position_xy"])
        return delta / float(np.linalg.norm(delta))

    def sample_force(self, obj, num_frames, rng):
        """Horizontal F = m * a (with a ground-friction floor); dominoes are pushed toward the next block."""
        args = self.args
        if args.scenario == "jenga":
            speed_range = (args.jenga_perturb_target_speed_min, args.jenga_perturb_target_speed_max)
            force_scale = args.jenga_perturb_force_scale
        elif args.scenario == "domino":
            speed_range = (args.domino_perturb_target_speed_min, args.domino_perturb_target_speed_max)
            force_scale = 1.0
        else:
            speed_range = (args.perturb_target_speed_min, args.perturb_target_speed_max)
            force_scale = 1.0
        direction = self.domino_direction(obj) if args.scenario == "domino" else None

        target_speed = float(rng.uniform(*speed_range))
        acceleration = target_speed / max(num_frames / float(args.frame_rate), 1e-6)
        mass = self.body_mass(obj)
        if direction is None:
            theta = float(rng.uniform(0.0, 2 * np.pi))
            direction = (float(np.cos(theta)), float(np.sin(theta)))
        else:
            norm = float(np.hypot(direction[0], direction[1]))
            direction = (float(direction[0] / norm), float(direction[1] / norm))
        magnitude = max(mass * acceleration * force_scale, GROUND_FRICTION * mass * abs(float(self.scene.gravity[2])) * 1.1)
        force = (magnitude * direction[0], magnitude * direction[1], 0.0)
        return force, {"force_direction_xy": list(direction),
                       "domino_force_direction": "toward_next" if args.scenario == "domino" else None,
                       "target_speed": target_speed, "mass": mass, "acceleration": acceleration}

    def object_info(self, obj):
        return {
            "object_name": obj.name,
            "static_object_index": self.static_objects.index(obj) if obj in self.static_objects else -1,
            "block_layer": obj.metadata.get("layer_index"),
            "chain_index": obj.metadata.get("chain_index"),
        }

    # ------------------------------------------------------------ outputs

    def record_trajectories(self):
        super().record_trajectories()
        for meta, obj in zip(self.metadata["static_objects"], self.static_objects):
            meta["per_frame"] = utils.per_frame_positions(obj, self.scene.frame_end)

    def after_view(self, view_dir, meta):
        """Resolve the segmentation id of the perturbed object at the perturbation start frame."""
        if self.args.disable_segmentation or "perturbation" not in meta:
            return
        pert = meta["perturbation"]
        seg = utils.load_frame(os.path.join(view_dir, f"segmentation_{pert['start_frame']:05d}.npz"))
        seg_id = segmentation_id_at(seg, pert["object_image_position"])
        if seg_id is not None:
            pert["segmentation_id"] = seg_id
            utils.write_json(os.path.join(view_dir, "metadata.json"), meta)
            logging.info("Resolved perturbation segmentation_id=%s", seg_id)


def catmull_rom(control_points, num_samples):
    pts = np.asarray(control_points, dtype=float)
    samples = []
    for i in range(len(pts) - 3):
        p0, p1, p2, p3 = pts[i:i + 4]
        steps = max(8, num_samples // (len(pts) - 3))
        for t in np.linspace(0.0, 1.0, steps, endpoint=(i == len(pts) - 4)):
            samples.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t))
    return np.asarray(samples, dtype=float)


def arc_length_sample(curve, min_spacing, max_spacing):
    """Points along the curve, denser where the curve bends."""
    segments = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segments)])
    positions = [curve[0]]
    dist = min_spacing
    while dist < cumulative[-1]:
        idx = min(max(np.searchsorted(cumulative, dist), 1), len(curve) - 1)
        t = (dist - cumulative[idx - 1]) / max(cumulative[idx] - cumulative[idx - 1], 1e-8)
        positions.append(curve[idx - 1] * (1 - t) + curve[idx] * t)
        curvature = 0.0
        if 0 < idx < len(curve) - 1:
            v1, v2 = curve[idx] - curve[idx - 1], curve[idx + 1] - curve[idx]
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 > 1e-6 and n2 > 1e-6:
                curvature = 1.0 - np.dot(v1 / n1, v2 / n2)
        dist += max_spacing - (max_spacing - min_spacing) * min(1.0, curvature)
    return np.asarray(positions, dtype=float)


def segmentation_id_at(seg_map, target, tolerance=0.1):
    """Segmentation id whose mask centroid is closest to a normalized image position."""
    seg_map = seg_map.squeeze()
    height, width = seg_map.shape
    best_id, best_dist = None, float("inf")
    for uid in np.unique(seg_map):
        if uid <= 1:
            continue
        ys, xs = np.where(seg_map == uid)
        dist = np.sqrt((np.mean(xs) / width - target[0]) ** 2 + (np.mean(ys) / height - target[1]) ** 2)
        if dist < best_dist:
            best_id, best_dist = int(uid), dist
    return best_id if best_dist <= tolerance else None

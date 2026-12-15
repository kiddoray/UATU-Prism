"""slide / slide_down / slide_collide with a real-world scanned object as the dynamic object."""
import kubric as kb
import numpy as np

from scenarios import FAMILIES
from simulation import Simulation


class RealshotSimulation(Simulation):
    def __init__(self, args):
        super().__init__(args)
        self.family = FAMILIES["ood"]
        self.realshot = kb.AssetSource.from_manifest(args.realshot_manifest)
        self.metadata["realshot_asset"] = args.realshot_asset
        self.metadata["realshot_scale"] = args.realshot_scale

    def new_realshot(self, name, friction, restitution):
        """Add the scanned object to the scene; mass and inertia follow the volume scaling."""
        args = self.args
        obj = self.realshot.create(asset_id=args.realshot_asset, name=name, static=False)
        obj.scale = args.realshot_scale
        obj.metadata.update({"shape": args.realshot_asset, "size": args.realshot_scale, "material": "realshot",
                             "color": args.realshot_asset, "is_dynamic": True, "realshot": True})
        self.scene.add(obj)
        obj.friction = friction
        obj.restitution = restitution
        body_id = obj.linked_objects[self.simulator]
        client = self.simulator._physics_client
        mass, _, inertia = client.getDynamicsInfo(body_id, -1)[:3]
        volume_scale = args.realshot_scale ** 3
        client.changeDynamics(body_id, -1, mass=float(mass) * volume_scale,
                              localInertiaDiagonal=[float(v) * volume_scale for v in inertia], collisionMargin=0.001)
        return obj

    def sit_on(self, obj, z_surface, clearance=0.005):
        """Rest the collision mesh's lowest point slightly above z_surface."""
        aabb_min, _ = self.simulator._physics_client.getAABB(obj.linked_objects[self.simulator])
        x, y, z = obj.position
        obj.position = (float(x), float(y), float(z) + (float(z_surface) + clearance) - float(aabb_min[2]))

    def _place(self, kind, index, friction_range, restitution_range, pose_fn):
        friction = float(self.rng.uniform(*friction_range))
        restitution = float(self.rng.uniform(*restitution_range))
        for attempt in range(12):
            obj = self.new_realshot(f"{self.args.realshot_asset}_{kind}_{index}_{attempt}", friction, restitution)
            result = pose_fn(obj)
            if self.simulator.check_overlap(obj):
                self.scene.remove(obj)
                continue
            return obj, result
        raise RuntimeError(f"could not place {self.args.realshot_asset} ({kind}) without overlap")

    def place_sliding_objects(self, num_objects, speed_range):
        def pose(obj):
            kb.resample_while(obj, [kb.position_sampler(region=self.spec.spawn_region),
                                    kb.rotation_sampler(axis=[0, 0, 1])],
                              self.simulator.check_overlap, rng=self.rng)
            self.sit_on(obj, 0.0)

        objs = []
        for index in range(num_objects):
            obj, _ = self._place("slide", index, (0.15, 0.40), (0.05, 0.20), pose)
            speed = float(self.rng.uniform(*speed_range))
            dist = float(np.hypot(obj.position[0], obj.position[1]))
            obj.velocity = (float(-speed * obj.position[0] / dist), float(-speed * obj.position[1] / dist), 0.0)
            objs.append(obj)
        self.aim_at_static(objs, speed_range)
        return objs

    def place_slide_down_objects(self, platform, num_objects, speed_range, toward_dir=None, edge_inset=0.5):
        plat = platform.metadata["platform"]
        half_x, half_y, top_z = plat["half_x"], plat["half_y"], plat["top_height"]
        spawn_hx, spawn_hy = max(half_x - edge_inset, 0.05), max(half_y - edge_inset, 0.05)

        def pose(obj):
            obj.quaternion = kb.randomness.random_rotation(axis=(0, 0, 1), rng=self.rng)
            px, py = self._spawn_on_table(spawn_hx, spawn_hy, toward_dir)
            obj.position = (px, py, top_z + 0.2)
            self.sit_on(obj, top_z)
            return toward_dir if toward_dir is not None else self._nearest_edge(px, py, half_x, half_y)

        objs = []
        for index in range(num_objects):
            obj, (dx, dy) = self._place("slide_down", index, (0.12, 0.35), (0.05, 0.20), pose)
            speed = float(self.rng.uniform(*speed_range))
            obj.velocity = (float(speed * dx), float(speed * dy), 0.0)
            obj.metadata["slide_down"] = {"edge_dir": [dx, dy], "speed": speed}
            objs.append(obj)
        return objs

    def place_slide_collide_objects(self, wall, num_objects, speed_range):
        wall_y = wall.metadata["wall"]["y"]
        spawn_x = 0.35 * wall.metadata["wall"]["width"]

        def pose(obj):
            obj.quaternion = kb.randomness.random_rotation(axis=(0, 0, 1), rng=self.rng)
            obj.position = (float(self.rng.uniform(-spawn_x, spawn_x)), float(wall_y - self.rng.uniform(2.5, 3.0)), 0.2)
            self.sit_on(obj, 0.0)

        objs = []
        for index in range(num_objects):
            obj, _ = self._place("slide_collide", index, (0.08, 0.15), (0.45, 0.90), pose)
            speed = float(self.rng.uniform(*speed_range))
            obj.velocity = (0.0, speed, 0.0)
            obj.metadata["slide_collide"] = {"wall_y": wall_y, "speed": speed}
            objs.append(obj)
        return objs

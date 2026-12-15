"""Geometry, camera, material and I/O helpers."""
import json
import os
import subprocess

import bpy
import imageio_ffmpeg
import kubric as kb
import numpy as np
from kubric.randomness import CLEVR_COLORS


# ---------------------------------------------------------------- geometry

def project_points_to_image(points, scene):
    points_h = np.hstack((points, np.ones((points.shape[0], 1))))
    w, h = scene.resolution
    cam_info = kb.get_camera_info(scene.camera)
    points_camera = (np.linalg.inv(cam_info["R"]) @ points_h.T).T
    points_image = (cam_info["K"] @ points_camera[:, :3].T).T
    points_image = (points_image[:, :2] / points_image[:, 2][:, np.newaxis]) * np.array([w, h])
    return points_image.astype(int)


def footprint_coverage(obj, scene):
    """Image-area fraction of the object's front footprint (top-left to ground-bottom-left)."""
    mn, mx = obj.aabbox
    pts = project_points_to_image(np.array([[mn[0], mx[1], mx[2]], [mn[0], mn[1], 0]]), scene)
    area = abs((pts[0][0] - pts[1][0]) * (pts[0][1] - pts[1][1]))
    return area / (scene.resolution[0] * scene.resolution[1])


def fully_visible(obj, scene, margin=0.02):
    """True when all bbox corners project inside the image (with a relative margin)."""
    mn, mx = obj.aabbox
    corners = np.array([[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
    w, h = scene.resolution
    p = project_points_to_image(corners, scene)
    return bool(np.all((p[:, 0] >= w * margin) & (p[:, 0] < w * (1.0 - margin))
                       & (p[:, 1] >= h * margin) & (p[:, 1] < h * (1.0 - margin))))


def height_from_center(obj):
    return obj.position[2] - obj.aabbox[0][2]


def planar_radius(obj):
    mn, mx = obj.aabbox
    return 0.5 * float(max(mx[0] - mn[0], mx[1] - mn[1]))


# ---------------------------------------------------------------- metadata

def object_metadata(obj):
    meta = obj.metadata.copy()
    if hasattr(obj, "asset_id"):
        meta["asset_id"] = obj.asset_id
    mn, mx = obj.aabbox
    meta.update({
        "position": obj.position.tolist(),
        "quaternion": obj.quaternion.tolist(),
        "bbox_3d_min": mn.tolist(),
        "bbox_3d_max": mx.tolist(),
        "visual_center": ((mn + mx) / 2.0).tolist(),
        "scale": obj.scale.tolist(),
        "mass": obj.mass,
        "friction": obj.friction,
        "restitution": obj.restitution,
        "velocity": obj.velocity.tolist(),
        "angular_velocity": obj.angular_velocity.tolist(),
    })
    return meta


def per_frame_positions(obj, frame_end, scene):
    positions, quaternions, image_positions = [], [], []
    for frame in range(frame_end + 1):
        with obj.at_frame(frame):
            pos = obj.position.tolist()
            positions.append(pos)
            quaternions.append(obj.quaternion.tolist())
            image_positions.append(scene.camera.project_point(pos)[:2])
    return {"positions": positions, "quaternions": quaternions, "image_positions": image_positions}


def camera_metadata(camera):
    return {
        "position": camera.position.tolist(),
        "quaternion": camera.quaternion.tolist(),
        "fov": camera.field_of_view,
        "focal_length": camera.focal_length,
        "intrinsics": camera.intrinsics.tolist(),
        "sensor_width": camera.sensor_width,
        "sensor_height": camera.sensor_height,
        "matrix_world": camera.matrix_world.tolist(),
    }


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=4, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o))


# ---------------------------------------------------------------- frames / video

def save_frame(directory, prefix, idx, array):
    np.savez_compressed(os.path.join(directory, f"{prefix}_{idx:05d}.npz"), data=array)


def load_frame(path):
    return np.load(path)["data"]


def save_video(rgba, path, fps):
    """Encode a (T, H, W, 4) uint8 stack to H.264 mp4."""
    t, h, w, _ = rgba.shape
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "rgb24",
           "-r", str(fps), "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    proc.stdin.write(np.ascontiguousarray(rgba[..., :3]).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed encoding {path}")


# ---------------------------------------------------------------- materials / background

def set_world_hdri(renderer, hdri_path, rng):
    """HDRI lighting and visible background with a random z rotation."""
    rot_z = float(rng.uniform(-np.pi / 4, np.pi / 4))
    rotation = (0.0, 0.0, rot_z)
    renderer._set_ambient_light_hdri(hdri_path, hdri_rotation=rotation)
    renderer._set_background_hdri(hdri_path, hdri_rotation=rotation)
    renderer.background_transparency = False
    return {"x_radians": 0.0, "y_radians": 0.0, "z_radians": rot_z,
            "x_degrees": 0.0, "y_degrees": 0.0, "z_degrees": float(np.degrees(rot_z))}


def sample_distinct_colors(n, rng):
    """Distinct (label, Color) pairs from the CLEVR palette."""
    names = list(CLEVR_COLORS.keys())
    rng.shuffle(names)
    chosen = names[:n] + [names[i % len(names)] for i in range(n - len(names))]
    return [(name, CLEVR_COLORS[name]) for name in chosen]


def apply_glossy_material(obj, rng, color, color_label):
    obj.material = kb.PrincipledBSDFMaterial(
        color=color,
        metallic=float(rng.uniform(0.0, 0.1)),
        roughness=float(rng.uniform(0.1, 0.4)),
        specular=float(rng.uniform(0.8, 1.0)),
    )


def load_json(path):
    with open(path) as f:
        return json.load(f)


def texture_paths(texture_dir, entry):
    """Absolute paths of the maps listed in a texture-manifest entry (missing maps -> None)."""
    root = os.path.join(texture_dir, entry["id"])
    return {k: os.path.join(root, entry[k]) if entry[k] else None for k in ("diffuse", "normal", "roughness")}


def apply_pbr_ground_texture(ground_bl, rng, textures, texture_dir):
    """Random 4K PBR ground material (BOX projection) on a Blender plane."""
    texture_type = rng.choice(["wood", "concrete", "ground"])
    entry = rng.choice(textures[texture_type])
    maps = texture_paths(texture_dir, entry)

    mat = bpy.data.materials.new(name="Ground_Material")
    ground_bl.data.materials.append(mat)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    for node in list(nodes):
        nodes.remove(node)
    principled = nodes.new(type="ShaderNodeBsdfPrincipled")
    output = nodes.new(type="ShaderNodeOutputMaterial")
    links.new(principled.outputs["BSDF"], output.inputs["Surface"])
    tex_coord = nodes.new(type="ShaderNodeTexCoord")
    mapping = nodes.new(type="ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (5.0, 5.0, 1.0)
    links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])

    if maps["diffuse"]:
        tex = nodes.new(type="ShaderNodeTexImage")
        tex.image = bpy.data.images.load(maps["diffuse"])
        tex.projection = "BOX"
        tex.projection_blend = 0.15
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        links.new(tex.outputs["Color"], principled.inputs["Base Color"])
    if maps["normal"]:
        tex = nodes.new(type="ShaderNodeTexImage")
        tex.image = bpy.data.images.load(maps["normal"])
        tex.image.colorspace_settings.name = "Non-Color"
        normal_map = nodes.new(type="ShaderNodeNormalMap")
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        links.new(tex.outputs["Color"], normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], principled.inputs["Normal"])
    if maps["roughness"]:
        tex = nodes.new(type="ShaderNodeTexImage")
        tex.image = bpy.data.images.load(maps["roughness"])
        tex.image.colorspace_settings.name = "Non-Color"
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        links.new(tex.outputs["Color"], principled.inputs["Roughness"])
    return {"ground_texture": entry["id"], "ground_texture_type": texture_type}


# ---------------------------------------------------------------- camera

def frame_objects(scene, objects, rng, focal_length, sensor_width, extra_bounds=None,
                  elevation_range=(5.0, 45.0), frame_padding=1.2, max_dolly_steps=50, dolly_step=0.15,
                  azimuth_range=(-100.0, -80.0), distance_range=(0.8, 1.4), visible=fully_visible):
    """Place a camera that frames the objects' bbox, then dolly out until all are fully visible."""
    bounds = [obj.aabbox for obj in objects] + [(np.asarray(mn, float), np.asarray(mx, float))
                                               for mn, mx in (extra_bounds or [])]
    scene_min = np.min([b[0] for b in bounds], axis=0)
    scene_max = np.max([b[1] for b in bounds], axis=0)
    center = (scene_min + scene_max) / 2.0
    extent = scene_max - scene_min

    width, height = scene.resolution
    h_fov = 2 * np.arctan(sensor_width / (2 * focal_length))
    v_fov = 2 * np.arctan((sensor_width / (width / height)) / (2 * focal_length))
    h_extent = float(max(extent[0], extent[1], 0.4))
    v_extent = float(max(extent[2], 0.25))

    elevation = float(rng.uniform(*elevation_range))
    azimuth = float(rng.uniform(*azimuth_range))
    dist_factor = float(rng.uniform(*distance_range))
    el, az = np.radians(elevation), np.radians(azimuth)
    distance = max(h_extent / (2 * np.tan(h_fov / 2)), v_extent / (2 * np.tan(v_fov / 2)), 2.0)
    distance *= float(frame_padding) * dist_factor
    offset = np.array([distance * np.cos(el) * np.sin(az),
                       -distance * np.cos(el) * np.cos(az),
                       distance * np.sin(el)])

    scene.camera = kb.PerspectiveCamera(focal_length=focal_length, sensor_width=sensor_width,
                                        position=tuple((center + offset).tolist()))
    scene.camera.look_at(tuple(center.tolist()))
    steps = 0
    while steps < max_dolly_steps and not all(visible(obj, scene) for obj in objects):
        view_dir = np.array(scene.camera.position) - center
        view_dir /= np.linalg.norm(view_dir)
        scene.camera.position = tuple((np.array(scene.camera.position) + view_dir * dolly_step).tolist())
        scene.camera.look_at(tuple(center.tolist()))
        steps += 1

    return {
        "composition_style": "center",
        "distance_variation_factor": dist_factor,
        "elevation_degrees": elevation,
        "azimuth_degrees": azimuth,
        "distance": float(np.linalg.norm(np.array(scene.camera.position) - center)),
        "look_at_point": center.tolist(),
        "scene_center": center.tolist(),
        "scene_extent": extent.tolist(),
        "horizontal_fov_degrees": float(np.degrees(h_fov)),
        "vertical_fov_degrees": float(np.degrees(v_fov)),
        "dolly_steps": steps,
        "all_objects_visible_frame1": all(visible(obj, scene) for obj in objects),
    }


def views_around_anchor(anchor_position, look_at, num_views):
    """The anchor view plus extra views on a wide azimuth/elevation grid around the same look-at."""
    anchor_position, look_at = tuple(anchor_position), tuple(look_at)
    if num_views == 1:
        return [{"position": anchor_position, "look_at": look_at}]

    offset = np.asarray(anchor_position, float) - np.asarray(look_at, float)
    distance = float(np.linalg.norm(offset))
    azimuth = float(np.arctan2(offset[1], offset[0]))
    elevation = float(np.arctan2(offset[2], np.hypot(offset[0], offset[1])))

    num_extra = num_views - 1
    n_az = max(3, int(round(np.sqrt(num_extra * 1.8))))
    n_el = max(2, int(np.ceil(num_extra / max(1, n_az - 1))))
    candidates = []
    for d_el in np.linspace(np.radians(-25.0), np.radians(15.0), n_el):
        el = float(np.clip(elevation + d_el, np.radians(5.0), np.radians(55.0)))
        for d_az in np.linspace(-np.pi / 2, np.pi / 2, n_az):
            if abs(d_az) < 1e-9 and abs(el - elevation) < 1e-9:
                continue
            candidates.append((float(d_az), el))
    if len(candidates) > num_extra:
        candidates = [candidates[i] for i in np.linspace(0, len(candidates) - 1, num_extra, dtype=int)]

    views = [{"position": anchor_position, "look_at": look_at, "is_anchor": True}]
    for d_az, el in candidates:
        horiz = distance * np.cos(el)
        pos = np.asarray(look_at, float) + np.array([horiz * np.cos(azimuth + d_az),
                                                     horiz * np.sin(azimuth + d_az),
                                                     distance * np.sin(el)])
        views.append({"position": tuple(pos.tolist()), "look_at": look_at})
    return views

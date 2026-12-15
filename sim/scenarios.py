"""Scenario and scenario-family constants."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"

KUBASIC_SHAPES = ("cube", "cylinder", "sphere", "cone", "torus", "gear",
                  "torus_knot", "sponge", "spot", "teapot", "suzanne")


@dataclass(frozen=True)
class Family:
    kubasic_shapes: tuple
    ground_size: float
    slide_speed: tuple


FAMILIES = {
    "core": Family(KUBASIC_SHAPES, 20.0, (1.5, 3.0)),
    "ood": Family(KUBASIC_SHAPES[:-1], 50.0, (2.0, 4.0)),
    "blocks": Family(KUBASIC_SHAPES, 10.0, (1.5, 3.0)),
}


@dataclass(frozen=True)
class Scenario:
    family: str
    # Bounds of an rng.randint draw made at start-up (only "fall" uses the value).
    num_dynamic_range: tuple = None
    spawn_region: np.ndarray = None


GROUND_REGION = np.array([(-2.0, -2.0, 0.0), (2.0, 2.0, 0.5)])

SCENARIOS = {
    "fall": Scenario("core", (1, 2), np.array([(-0.5, -0.5, 0.5), (0.5, 0.5, 2.0)])),
    "throw": Scenario("core", (3, 6)),
    "parabola": Scenario("core", (3, 6)),
    "simple": Scenario("core", (1, 3), GROUND_REGION),
    "slide": Scenario("core", (1, 3), GROUND_REGION),
    "slide_down": Scenario("core", (1, 3)),
    "slide_slope": Scenario("ood", (1, 3)),
    "slide_collide": Scenario("ood", (1, 3)),
    "slide_linear_static": Scenario("ood", (1, 3)),
    "slide_linear_slide": Scenario("ood", (1, 3)),
    "jenga": Scenario("blocks"),
    "jenga_collide": Scenario("blocks"),
    "domino": Scenario("blocks"),
}

BLOCK_SCENARIOS = ("jenga", "jenga_collide", "domino")
REALSHOT_SCENARIOS = ("slide", "slide_down", "slide_collide")

# Static obstacles: region for throw/parabola, and for simple/slide.
WIDE_STATIC_REGION = [[-1.0, -1.0, 0.02], [1.0, 1.0, 0.50]]
CENTER_STATIC_REGION = np.array([(-0.3, -0.3, 0.0), (0.3, 0.3, 1.0)])
SLIDE_DOWN_SIZE = (0.40, 0.60)

# Seed of a sample = offset + sample id.
SEED_OFFSETS = {
    "fall": 1000000,
    "throw": 2000000,
    "simple": 4000000,
    "parabola": 5000000,
    "slide": 6000000,
    "jenga": 7000000,
    "domino": 8000000,
    "jenga_collide": 9000000,
    "slide_down": 12000000,
    "slide_slope": 13000000,
    "slide_collide": 14000000,
    "slide_linear_static": 15000000,
    "slide_linear_slide": 16000000,
}

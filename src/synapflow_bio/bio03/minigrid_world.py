"""Bio World 0.1 built on REAL `minigrid` (`minigrid.core.grid.Grid` & `WorldObj`).

STRICT ANTI-CHEATING GUARANTEES (P0-3 / BIO-0010):
  - NEVER exposes MiniGrid's pre-disentangled `(OBJECT_ID, COLOR_ID, STATE)` tensor
    to the neural network!
  - Renders cells into ENTANGLED continuous RGB + spatial-edge visual patches (`[H, W, 3]`)
    plus a high-resolution central fovea patch driven strictly by the agent's own `gaze_p`.
  - NEVER exposes target coordinates or correct fixation targets to the agent!
  - Includes a built-in Noisy-TV random blinking patch for Stage 0 curiosity immunity tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, COLORS
from minigrid.core.grid import Grid
from minigrid.core.world_object import Ball, Box, Key

# Map geometric shapes to real MiniGrid WorldObj subclasses
SHAPE_TO_OBJ = {
    "circle": Ball,
    "square": Box,
    "triangle": Key,
}
COLOR_LIST = ("red", "blue", "yellow", "green")
SHAPE_LIST = ("circle", "square", "triangle")


@dataclass
class SceneObjectSpec:
    pos: tuple[int, int]  # (x, y) in grid coordinates
    color: str            # 'red' | 'blue' | 'yellow' | 'green'
    shape: str            # 'circle' | 'square' | 'triangle'


class BioWorldMiniGrid:
    """Entangled-vision MiniGrid wrapper with active foveation & Noisy-TV distractor."""

    def __init__(self, width: int = 6, height: int = 4, seed: int = 42, include_noisy_tv: bool = False) -> None:
        self.width = int(width)
        self.height = int(height)
        self.rng = np.random.default_rng(seed)
        self.include_noisy_tv = bool(include_noisy_tv)
        self.noisy_tv_pos = (width - 1, height - 1)
        self.grid = Grid(width, height)
        self.objects: list[SceneObjectSpec] = []
        self.gaze_p: tuple[int, int] = (0, 0)
        self.agent_pos: tuple[int, int] = (0, 0)
        self.step_num = 0

    def reset_with_objects(self, specs: list[SceneObjectSpec], agent_pos: tuple[int, int] = (0, 0)) -> None:
        self.grid = Grid(self.width, self.height)
        self.objects = list(specs)
        for sp in specs:
            obj_cls = SHAPE_TO_OBJ[sp.shape]
            self.grid.set(sp.pos[0], sp.pos[1], obj_cls(color=sp.color))
        self.agent_pos = agent_pos
        self.gaze_p = (0, 0)
        self.step_num = 0

    def _render_cell_entangled_rgb_edge(self, x: int, y: int) -> np.ndarray:
        """Return ENTANGLED continuous feature vector [8]: (R, G, B, edge_h, edge_v, diag, brightness, tv_flag).

        Colors & shapes are rendered into mixed pixel RGB + oriented edge intensities
        (zero symbolic COLOR_ID / OBJECT_ID passed to the agent!).
        """
        if self.include_noisy_tv and (x, y) == self.noisy_tv_pos:
            # Pure unpredictable random blinking pixels ("Noisy TV"!)
            return self.rng.uniform(0.0, 1.0, size=8).astype(np.float32)

        obj = self.grid.get(x, y)
        if obj is None:
            return np.zeros(8, dtype=np.float32)

        # True RGB from minigrid.core.constants.COLORS normalized to [0,1]
        rgb = np.asarray(COLORS[obj.color], dtype=np.float32) / 255.0
        # Oriented spatial edge energy computed from geometric silhouette (circle/square/triangle)
        if isinstance(obj, Ball):       # circle: isotropic radial gradient
            edges = np.array([0.45, 0.45, 0.45], dtype=np.float32)
        elif isinstance(obj, Box):      # square: strong horizontal & vertical edges, weak diag
            edges = np.array([0.90, 0.90, 0.10], dtype=np.float32)
        else:                           # triangle (Key): strong diagonal + base edge
            edges = np.array([0.85, 0.20, 0.95], dtype=np.float32)

        # Add slight deterministic sensor noise so representations are realistic continuous vectors
        noise = self.rng.normal(0.0, 0.02, size=6).astype(np.float32)
        vec6 = np.clip(np.concatenate([rgb, edges]) + noise, 0.0, 1.0)
        brightness = float(np.mean(vec6[:3]))
        return np.concatenate([vec6, np.array([brightness, 0.0], dtype=np.float32)]).astype(np.float32)

    def observe_entangled_vector(self) -> np.ndarray:
        """Observe full low-res entangled visual frame flattened to [64] (fixed projection)."""
        cells = []
        for y in range(self.height):
            for x in range(self.width):
                cells.append(self._render_cell_entangled_rgb_edge(x, y))
        raw = np.concatenate(cells, axis=0)  # width*height*8
        # Pad or slice deterministically to 64 floats for Bio03Kernel input bus
        out = np.zeros(64, dtype=np.float32)
        n = min(64, len(raw))
        out[:n] = raw[:n]
        return out

    def observe_fovea_patch(self) -> np.ndarray:
        """Return ENTANGLED 8-dim patch strictly at current `gaze_p` (P0-3)."""
        return self._render_cell_entangled_rgb_edge(self.gaze_p[0], self.gaze_p[1])

    def observe_peripheral_salience(self) -> np.ndarray:
        """Return visual contrast/change salience map (NO color/shape/target labels!)."""
        sal = np.zeros((self.height, self.width), dtype=np.float32)
        for y in range(self.height):
            for x in range(self.width):
                v = self._render_cell_entangled_rgb_edge(x, y)
                sal[y, x] = float(np.linalg.norm(v))
        return sal

    def action_fixate(self, pos: tuple[int, int]) -> np.ndarray:
        self.gaze_p = (max(0, min(self.width - 1, pos[0])), max(0, min(self.height - 1, pos[1])))
        return self.observe_fovea_patch()

    def action_move_agent(self, dx: int, dy: int) -> tuple[np.ndarray, float]:
        nx = max(0, min(self.width - 1, self.agent_pos[0] + dx))
        ny = max(0, min(self.height - 1, self.agent_pos[1] + dy))
        reward = -0.1 if (nx, ny) == self.agent_pos else 0.0
        self.agent_pos = (nx, ny)
        self.step_num += 1
        obs = self.observe_entangled_vector()
        # Encode agent position purely inside spatial patch energy (last channel of cell)
        idx = min(63, (ny * self.width + nx) * 8 + 7)
        obs[idx] = 1.0
        return obs, reward

    def render_ui_grid(self) -> dict[str, Any]:
        """Export visual grid metadata for the Chinese WebUI (real state only)."""
        objs = [
            {"x": o.pos[0], "y": o.pos[1], "color": o.color, "shape": o.shape}
            for o in self.objects
        ]
        return {
            "width": self.width,
            "height": self.height,
            "objects": objs,
            "gaze_p": list(self.gaze_p),
            "agent_pos": list(self.agent_pos),
            "include_noisy_tv": self.include_noisy_tv,
            "noisy_tv_pos": list(self.noisy_tv_pos) if self.include_noisy_tv else None,
        }

    # --- Scene constructors for Bio 0.3 RC1 Stages 0..3 ---

    @staticmethod
    def make_stage1_left_or_right(color: str, shape: str, side: str = "left", seed: int = 1) -> BioWorldMiniGrid:
        w = BioWorldMiniGrid(width=4, height=3, seed=seed)
        pos = (0, 1) if side == "left" else (3, 1)
        other_pos = (3, 1) if side == "left" else (0, 1)
        other_color = "blue" if color != "blue" else "yellow"
        w.reset_with_objects([SceneObjectSpec(pos, color, shape), SceneObjectSpec(other_pos, other_color, "square")])
        return w

    @staticmethod
    def make_stage3_strict_2x2(seed: int = 1) -> tuple[BioWorldMiniGrid, tuple[int, int]]:
        """Strict 2x2 matrix: {red tri, red cir, blue tri, blue cir} with randomized positions!

        Prevents any single-attribute shortcut (picking only red OR only tri scores <= 50%).
        """
        rng = np.random.default_rng(seed)
        positions = [(0, 0), (3, 0), (0, 2), (3, 2)]
        rng.shuffle(positions)
        specs = [
            SceneObjectSpec(positions[0], "red", "triangle"),
            SceneObjectSpec(positions[1], "red", "circle"),
            SceneObjectSpec(positions[2], "blue", "triangle"),
            SceneObjectSpec(positions[3], "blue", "circle"),
        ]
        w = BioWorldMiniGrid(width=4, height=3, seed=seed)
        w.reset_with_objects(specs)
        return w, positions[0]  # target pos returned ONLY to external evaluator!

    @staticmethod
    def make_stage3_absent_target(seed: int = 1) -> BioWorldMiniGrid:
        """Absent-target scene: {red circle, blue triangle, yellow square} -> NO red triangle!"""
        rng = np.random.default_rng(seed)
        positions = [(0, 0), (2, 1), (3, 2)]
        rng.shuffle(positions)
        specs = [
            SceneObjectSpec(positions[0], "red", "circle"),
            SceneObjectSpec(positions[1], "blue", "triangle"),
            SceneObjectSpec(positions[2], "yellow", "square"),
        ]
        w = BioWorldMiniGrid(width=4, height=3, seed=seed)
        w.reset_with_objects(specs)
        return w

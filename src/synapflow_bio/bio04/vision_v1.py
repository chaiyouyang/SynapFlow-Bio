"""Real RGB MiniGrid renderer & semantic-free fixed V1 filter bank (Bio 0.4).

Strictly fixes BIO-0015 audit items #2 and #6:
  - Renders actual RGB pixels from MiniGrid (`grid.render(tile_size=8)` -> 24x24x3)
    with ZERO object-class edge lookup tables.
  - Converts RGB crops via fixed, semantic-free V1 luminance, color-opponent
    (R-G, B-Y), and 4 oriented Gabor filters (0/45/90/135 deg) -> 256 visual spikes.
  - Active foveation wrapper NEVER passes target coordinates to the agent;
    gaze shifts (`FIXATE(dx, dy)`) are driven solely by local visual salience
    and neural outputs.
  - Provides real uniform/Gaussian RGB pixel noise frames for P0-2 centered-residual
    anti-noise neurogenesis testing (BIO-0023 #5).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.world_object import Ball, Box, Key

OBJECT_FACTORY = {
    "ball": Ball,
    "box": Box,
    "key": Key,
}


def make_gabor_bank(ksize: int = 5, sigma: float = 1.4, lambd: float = 3.5) -> np.ndarray:
    """Create 4 fixed zero-mean oriented Gabor filters (0, 45, 90, 135 deg)."""
    half = ksize // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    bank = []
    for theta in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
        xr = xx * math.cos(theta) + yy * math.sin(theta)
        yr = -xx * math.sin(theta) + yy * math.cos(theta)
        gb = np.exp(-0.5 * (xr**2 + (0.7 * yr) ** 2) / (sigma**2)) * np.cos(2.0 * math.pi * xr / lambd)
        gb -= float(gb.mean())
        norm = float(np.linalg.norm(gb)) + 1e-8
        bank.append((gb / norm).astype(np.float32))
    return np.stack(bank, axis=0)


def _conv2d_same(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            out += kernel[dy, dx] * padded[dy : dy + h, dx : dx + w]
    return out


class SemanticFreeV1Encoder:
    """Fixed retina -> V1 filter bank mapping real RGB (H, W, 3) -> 256-dim visual vector."""

    def __init__(self, out_dim: int = 256, crop_size: int = 16) -> None:
        self.out_dim = int(out_dim)
        self.crop_size = int(crop_size)
        self.gabors = make_gabor_bank()

    def encode_rgb(self, rgb: np.ndarray) -> np.ndarray:
        """Encode normalized RGB [H, W, 3] in [0, 1] into 256 non-negative V1 spikes."""
        if rgb.dtype != np.float32:
            arr = rgb.astype(np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0
        else:
            arr = rgb if rgb.max() <= 1.5 else (rgb / 255.0)

        h, w, _ = arr.shape
        # Resample to fixed 4x4 spatial pooling cells -> 16 cells x 16 channels = 256 dims
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        rg = r - g
        by = 0.5 * (r + g) - b

        # Signed opponent maps (positive & negative rectified) -> 6 channels
        # Plus 4 Gabor orientation energies (positive & negative rectified) -> 8 channels
        # Plus luminance & local contrast -> 2 channels  => TOTAL 16 channels!
        chans = [
            np.maximum(rg, 0.0), np.maximum(-rg, 0.0),
            np.maximum(by, 0.0), np.maximum(-by, 0.0),
            np.maximum(r - 0.5 * (g + b), 0.0), np.maximum(b - 0.5 * (r + g), 0.0),
            lum,
            np.abs(_conv2d_same(lum, np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32) / 4.0)),
        ]
        for gb in self.gabors:
            resp = _conv2d_same(lum, gb)
            chans.append(np.maximum(resp, 0.0))
            chans.append(np.maximum(-resp, 0.0))

        maps = np.stack(chans, axis=0)  # [16, H, W]
        feats = np.zeros((16, 4, 4), dtype=np.float32)
        for gy in range(4):
            y0, y1 = int(gy * h / 4), max(int((gy + 1) * h / 4), int(gy * h / 4) + 1)
            for gx in range(4):
                x0, x1 = int(gx * w / 4), max(int((gx + 1) * w / 4), int(gx * w / 4) + 1)
                feats[:, gy, gx] = maps[:, y0:y1, x0:x1].mean(axis=(1, 2))

        vec = feats.reshape(-1)
        if vec.shape[0] != self.out_dim:
            out = np.zeros(self.out_dim, dtype=np.float32)
            n = min(self.out_dim, vec.shape[0])
            out[:n] = vec[:n]
            vec = out
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
        return vec.astype(np.float32)

    def peripheral_salience_grid(self, rgb: np.ndarray, n_cells_x: int = 5, n_cells_y: int = 3) -> np.ndarray:
        """Compute purely pixel-based luminance/chroma contrast map (ZERO target info!)."""
        arr = rgb.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        h, w, _ = arr.shape
        bg = arr.mean(axis=(0, 1), keepdims=True)
        diff = np.linalg.norm(arr - bg, axis=2)  # [H, W] contrast from scene mean
        sal = np.zeros((n_cells_y, n_cells_x), dtype=np.float32)
        for gy in range(n_cells_y):
            y0, y1 = int(gy * h / n_cells_y), max(int((gy + 1) * h / n_cells_y), int(gy * h / n_cells_y) + 1)
            for gx in range(n_cells_x):
                x0, x1 = int(gx * w / n_cells_x), max(int((gx + 1) * w / n_cells_x), int(gx * w / n_cells_x) + 1)
                sal[gy, gx] = float(diff[y0:y1, x0:x1].mean())
        return sal


class RealMiniGridWorld:
    """Real RGB MiniGrid scene renderer (zero class-based edge vectors, zero target coord leaks)."""

    def __init__(self, width: int = 5, height: int = 3, tile_size: int = 8) -> None:
        self.width = int(width)
        self.height = int(height)
        self.tile_size = int(tile_size)
        self.v1 = SemanticFreeV1Encoder(out_dim=256)

    def render_scene(self, objects: list[tuple[int, int, str, str]]) -> np.ndarray:
        """Render real MiniGrid RGB frame [height*tile, width*tile, 3] in float32 [0, 1]."""
        grid = Grid(self.width, self.height)
        for x, y, kind, color in objects:
            obj = OBJECT_FACTORY[kind](color)
            grid.set(int(x), int(y), obj)
        img = grid.render(tile_size=self.tile_size, agent_pos=None, highlight_mask=None)
        return (img.astype(np.float32) / 255.0)

    def foveate_crop(self, rgb: np.ndarray, gaze_x: int, gaze_y: int) -> np.ndarray:
        """Extract real pixel crop centered on agent's own gaze cell (gaze_x, gaze_y)."""
        ts = self.tile_size
        gx = max(0, min(self.width - 1, int(gaze_x)))
        gy = max(0, min(self.height - 1, int(gaze_y)))
        y0, y1 = gy * ts, (gy + 1) * ts
        x0, x1 = gx * ts, (gx + 1) * ts
        return rgb[y0:y1, x0:x1, :]

    def encode_fovea(self, rgb: np.ndarray, gaze_x: int, gaze_y: int) -> np.ndarray:
        return self.v1.encode_rgb(self.foveate_crop(rgb, gaze_x, gaze_y))

    def random_pixel_noise(self, rng: np.random.Generator, mode: str = "uniform") -> np.ndarray:
        """Generate genuine non-negative RGB pixel noise for BIO-0023 #5 control."""
        h = self.height * self.tile_size
        w = self.width * self.tile_size
        if mode == "gaussian":
            img = np.clip(0.5 + rng.standard_normal((h, w, 3)) * 0.28, 0.0, 1.0).astype(np.float32)
        else:
            img = rng.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
        return img

    def observe_active_foveation_trial(
        self,
        objects: list[tuple[int, int, str, str]],
        rng: np.random.Generator,
        n_saccades: int = 3,
    ) -> dict[str, Any]:
        """Agent chooses where to look SOLELY from peripheral pixel salience (no target coords!)."""
        rgb = self.render_scene(objects)
        sal = self.v1.peripheral_salience_grid(rgb, self.width, self.height)
        gaze_x = int(rng.integers(0, self.width))
        gaze_y = int(rng.integers(0, self.height))
        visited: set[tuple[int, int]] = set()
        observations: list[tuple[tuple[int, int], np.ndarray, float]] = []

        for _ in range(n_saccades):
            visited.add((gaze_x, gaze_y))
            vec = self.encode_fovea(rgb, gaze_x, gaze_y)
            observations.append(((gaze_x, gaze_y), vec, float(sal[gaze_y, gaze_x])))
            # Inhibition-of-return on already visited cells -> pick highest remaining pixel contrast
            masked = sal.copy()
            for vx, vy in visited:
                masked[vy, vx] = -1.0
            best_idx = int(np.argmax(masked))
            gaze_y, gaze_x = divmod(best_idx, self.width)

        return {"rgb_shape": list(rgb.shape), "observations": observations}

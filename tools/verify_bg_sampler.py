#!/usr/bin/env python3
"""Verify background sampler consistency."""

import argparse
import json
import math
import os
import random
from typing import Dict, List, Tuple
import struct

import numpy as np

try:
    import bg_sampler_cpp  # optional pybind module
except ImportError:  # pragma: no cover
    bg_sampler_cpp = None


class OctreeAsset:
    def __init__(self, meta: Dict, nodes: List[Dict], leaves: List[Dict],
                 sigma: np.ndarray, sh: np.ndarray) -> None:
        self.meta = meta
        self.nodes = nodes
        self.leaves = leaves
        self.sigma = sigma
        self.sh = sh
        self.leaf_lookup = {leaf["leaf_id"]: leaf for leaf in leaves}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify background sampler")
    parser.add_argument("--asset_dir", required=True)
    parser.add_argument("--num_rays", type=int, default=64)
    return parser.parse_args()


def load_asset(asset_dir: str) -> OctreeAsset:
    with open(os.path.join(asset_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    nodes = []
    with open(os.path.join(asset_dir, "nodes.bin"), "rb") as f:
        record = f.read(24)
        while record:
            child_mask, level, _, first_child, cx, cy, cz, half = \
                struct.unpack("<BBHi3ff", record)
            nodes.append({
                "child_mask": int(child_mask),
                "level": int(level),
                "first_child": int(first_child),
                "center": [float(cx), float(cy), float(cz)],
                "half_size": float(half),
            })
            record = f.read(24)
    leaves = []
    with open(os.path.join(asset_dir, "leaves.bin"), "rb") as f:
        record = f.read(16)
        while record:
            leaf_id, level, sigma_index, sh_index = struct.unpack(
                "<iB3xii", record)
            leaves.append({
                "leaf_id": int(leaf_id),
                "level": int(level),
                "sigma_index": int(sigma_index),
                "sh_index": int(sh_index),
            })
            record = f.read(16)
    sigma = np.fromfile(os.path.join(asset_dir, "sigma.bin"), dtype=np.float32)
    sh = np.fromfile(os.path.join(asset_dir, "sh.bin"), dtype=np.float32)
    return OctreeAsset(meta, nodes, leaves, sigma, sh)


def eval_sh(sh_deg: int, direction: np.ndarray) -> np.ndarray:
    dir_norm = direction / np.linalg.norm(direction)
    x, y, z = dir_norm
    basis = np.zeros(sh_deg, dtype=np.float32)
    basis[0] = 0.28209479177387814
    if sh_deg == 1:
        return basis
    basis[1] = -0.4886025119029199 * y
    basis[2] = 0.4886025119029199 * z
    basis[3] = -0.4886025119029199 * x
    if sh_deg <= 4:
        return basis
    basis[4] = 1.0925484305920792 * x * y
    basis[5] = -1.0925484305920792 * y * z
    basis[6] = 0.31539156525252005 * (3.0 * z * z - 1.0)
    basis[7] = -1.0925484305920792 * x * z
    basis[8] = 0.5462742152960396 * (x * x - y * y)
    return basis


def sample_python(asset: OctreeAsset, origin: np.ndarray,
                  direction: np.ndarray) -> np.ndarray:
    aabb_min = np.array(asset.meta.get("aabb.min", [-1, -1, -1]), dtype=np.float32)
    aabb_max = np.array(asset.meta.get("aabb.max", [1, 1, 1]), dtype=np.float32)
    inv_dir = 1.0 / direction
    t0 = np.max((aabb_min - origin) * inv_dir)
    t1 = np.min((aabb_max - origin) * inv_dir)
    if t0 > t1:
        return np.zeros(3, dtype=np.float32)
    leaf = asset.leaves[0]
    sigma = asset.sigma[leaf["sigma_index"]]
    coeff = asset.sh[leaf["sh_index"]: leaf["sh_index"] + asset.meta["sh_deg"] * 3]
    basis = eval_sh(asset.meta["sh_deg"], direction)
    rgb = np.zeros(3, dtype=np.float32)
    for i in range(asset.meta["sh_deg"]):
        rgb += coeff[i * 3:(i + 1) * 3] * basis[i]
    alpha = 1.0 - math.exp(-sigma * (t1 - t0))
    return rgb * alpha


def main() -> None:
    args = parse_args()
    asset = load_asset(args.asset_dir)
    rng = random.Random(42)
    errors = []
    for _ in range(args.num_rays):
        origin = np.array([rng.uniform(-1.0, 1.0) for _ in range(3)],
                          dtype=np.float32)
        direction = np.array([rng.uniform(-1.0, 1.0) for _ in range(3)],
                              dtype=np.float32)
        direction /= np.linalg.norm(direction)
        py_rgb = sample_python(asset, origin, direction)
        if bg_sampler_cpp is not None:
            cpp_rgb = np.array(bg_sampler_cpp.sample(origin.tolist(),
                                                     direction.tolist()),
                               dtype=np.float32)
            errors.append(np.max(np.abs(py_rgb - cpp_rgb)))
    if errors:
        print(f"Max error: {max(errors):.4e}, mean error: {np.mean(errors):.4e}")
    else:
        print("C++ sampler unavailable; only Python reference evaluated.")


if __name__ == "__main__":
    main()


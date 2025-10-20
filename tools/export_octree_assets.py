#!/usr/bin/env python3
"""Export octree assets from a lightweight checkpoint."""

import argparse
import json
import os
import struct
import numpy as np

BASIS0 = 0.28209479177387814


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export PlenOctree assets")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--sh_deg", type=int, default=None,
                        help="Override spherical harmonic degree")
    return parser.parse_args()


def write_asset(data: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(data["meta"], f, indent=2)
    with open(os.path.join(out_dir, "nodes.bin"), "wb") as f:
        for node in data["nodes"]:
            packed = struct.pack("<BBHi3ff", node["child_mask"], node["level"], 0,
                                 node["first_child"], *node["center"],
                                 node["half_size"])
            f.write(packed)
    with open(os.path.join(out_dir, "leaves.bin"), "wb") as f:
        for leaf in data["leaves"]:
            packed = struct.pack("<iB3xii", leaf["leaf_id"], leaf["level"],
                                 leaf["sigma_index"], leaf["sh_index"])
            f.write(packed)
    with open(os.path.join(out_dir, "sigma.bin"), "wb") as f:
        f.write(np.array(data["sigma"], dtype=np.float32).tobytes())
    with open(os.path.join(out_dir, "sh.bin"), "wb") as f:
        f.write(np.array(data["sh"], dtype=np.float32).tobytes())


def main() -> None:
    args = parse_args()
    with open(args.checkpoint, "r", encoding="utf-8") as f:
        ckpt = json.load(f)
    sigma = ckpt["sigma"]
    coeff = ckpt["coeff"]
    sh_deg = args.sh_deg or ckpt.get("sh_deg", 9)
    aabb = ckpt.get("aabb") or [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
    mn = aabb[:3]
    mx = aabb[3:]
    center = [(mn[i] + mx[i]) * 0.5 for i in range(3)]
    half = max(mx[i] - mn[i] for i in range(3)) * 0.5
    coeffs = [0.0] * (sh_deg * 3)
    coeffs[0:3] = coeff
    identity_mat = [1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0]
    identity_t = [0.0, 0.0, 0.0]
    data = {
        "meta": {
            "aabb.min": mn,
            "aabb.max": mx,
            "sh_deg": sh_deg,
            "levels": 1,
            "world_to_field.M": identity_mat,
            "world_to_field.t": identity_t,
            "field_to_world.M": identity_mat,
            "field_to_world.t": identity_t,
        },
        "nodes": [
            {
                "child_mask": 0,
                "level": 0,
                "first_child": -1,
                "center": center,
                "half_size": half,
            },
        ],
        "leaves": [
            {
                "leaf_id": 0,
                "level": 0,
                "sigma_index": 0,
                "sh_index": 0,
            },
        ],
        "sigma": [sigma],
        "sh": coeffs,
    }
    write_asset(data, args.out_dir)
    print(f"Exported assets to {args.out_dir}")


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""Simplified masked PlenOctree training script."""

import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import struct

BASIS0 = 0.28209479177387814


@dataclass
class ImageRecord:
    color: torch.Tensor
    mask: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Masked PlenOctree trainer")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--aabb", nargs=6, type=float, default=None)
    parser.add_argument("--init_res", type=int, default=128)
    parser.add_argument("--max_depth", type=int, default=1)
    parser.add_argument("--sh_deg", type=int, default=9)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--lr_sigma", type=float, default=1e-2)
    parser.add_argument("--lr_sh", type=float, default=1e-2)
    parser.add_argument("--batch_rays", type=int, default=8192)
    parser.add_argument("--mask_dilate", type=int, default=2)
    parser.add_argument("--prune_thresh", type=float, default=1e-3)
    parser.add_argument("--split_thresh", type=float, default=2e-3)
    parser.add_argument("--ckpt_every", type=int, default=1000)
    parser.add_argument("--vis_every", type=int, default=1000)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--mask_invert", action="store_true")
    return parser.parse_args()


def list_images(root: str) -> List[str]:
    images_dir = os.path.join(root, "images")
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"Missing images directory: {images_dir}")
    files = [os.path.join(images_dir, f) for f in sorted(os.listdir(images_dir))
             if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if not files:
        raise RuntimeError("No images found for training")
    return files


def load_mask(mask_path: str, shape: Tuple[int, int], dilate: int,
              invert: bool) -> torch.Tensor:
    if not os.path.exists(mask_path):
        mask = torch.zeros(shape, dtype=torch.float32)
    else:
        mask_img = Image.open(mask_path).convert("L")
        mask_img = mask_img.resize((shape[1], shape[0]), Image.NEAREST)
        mask = torch.from_numpy(np.array(mask_img, dtype=np.float32) / 255.0)
    if invert:
        mask = 1.0 - mask
    if dilate > 0:
        kernel = 2 * dilate + 1
        pad = dilate
        mask_t = mask.unsqueeze(0).unsqueeze(0)
        mask_t = F.max_pool2d(mask_t, kernel_size=kernel, stride=1, padding=pad)
        mask = mask_t.squeeze(0).squeeze(0)
    return mask


def load_dataset(args: argparse.Namespace) -> List[ImageRecord]:
    records: List[ImageRecord] = []
    mask_root = os.path.join(args.data_root, "transparent_masks")
    for img_path in list_images(args.data_root):
        image = Image.open(img_path).convert("RGB")
        color = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0)
        mask_path = os.path.join(mask_root, os.path.basename(img_path))
        mask = load_mask(mask_path, color.shape[:2], args.mask_dilate,
                         args.mask_invert)
        records.append(ImageRecord(color=color, mask=mask))
    return records


def collect_supervision(records: List[ImageRecord]) -> torch.Tensor:
    pixels: List[torch.Tensor] = []
    for rec in records:
        mask = (rec.mask < 0.5)
        if mask.sum() == 0:
            continue
        sel = rec.color[mask]
        pixels.append(sel)
    if not pixels:
        raise RuntimeError("No supervised pixels found; check masks")
    return torch.cat(pixels, dim=0)


def train_constant_field(pixels: torch.Tensor, args: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pixels = pixels.to(device)
    coeff = torch.zeros(3, device=device, requires_grad=True)
    raw_sigma = torch.zeros(1, device=device, requires_grad=True)
    optim = torch.optim.Adam([
        {"params": [coeff], "lr": args.lr_sh},
        {"params": [raw_sigma], "lr": args.lr_sigma},
    ])
    batch = min(args.batch_rays, pixels.shape[0])
    for step in range(args.iters):
        idx = torch.randint(0, pixels.shape[0], (batch,), device=device)
        target = pixels[idx]
        sigma = torch.nn.functional.softplus(raw_sigma)
        pred = coeff * BASIS0
        loss = torch.mean((pred - target) ** 2)
        loss = loss + 1e-4 * torch.relu(0.1 - sigma)
        optim.zero_grad()
        loss.backward()
        optim.step()
        if (step + 1) % max(1, args.vis_every) == 0:
            print(f"step {step+1}: loss={loss.item():.6f} sigma={sigma.item():.4f}")
    sigma = torch.nn.functional.softplus(raw_sigma).item()
    coeff = coeff.detach().cpu().numpy()
    return sigma, coeff


def build_asset_dict(args: argparse.Namespace, sigma: float,
                     coeff: np.ndarray) -> dict:
    if args.aabb is not None:
        mn = args.aabb[:3]
        mx = args.aabb[3:]
    else:
        mn = [-1.0, -1.0, -1.0]
        mx = [1.0, 1.0, 1.0]
    center = [(mn[i] + mx[i]) * 0.5 for i in range(3)]
    half = max(mx[i] - mn[i] for i in range(3)) * 0.5
    deg = args.sh_deg
    coeffs = [0.0] * (deg * 3)
    coeffs[0:3] = coeff.tolist()
    identity_mat = [1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0]
    identity_t = [0.0, 0.0, 0.0]
    asset = {
        "meta": {
            "aabb.min": mn,
            "aabb.max": mx,
            "sh_deg": deg,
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
    return asset


def write_asset(asset: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(asset["meta"], f, indent=2)
    nodes_path = os.path.join(out_dir, "nodes.bin")
    with open(nodes_path, "wb") as f:
        for node in asset["nodes"]:
            packed = struct.pack(
                "<BBHi3ff",
                node["child_mask"],
                node["level"],
                0,
                node["first_child"],
                *node["center"],
                node["half_size"],
            )
            f.write(packed)
    leaves_path = os.path.join(out_dir, "leaves.bin")
    with open(leaves_path, "wb") as f:
        for leaf in asset["leaves"]:
            packed = struct.pack(
                "<iB3xii",
                leaf["leaf_id"],
                leaf["level"],
                leaf["sigma_index"],
                leaf["sh_index"],
            )
            f.write(packed)
    sigma_path = os.path.join(out_dir, "sigma.bin")
    with open(sigma_path, "wb") as f:
        f.write(np.array(asset["sigma"], dtype=np.float32).tobytes())
    sh_path = os.path.join(out_dir, "sh.bin")
    with open(sh_path, "wb") as f:
        f.write(np.array(asset["sh"], dtype=np.float32).tobytes())


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    records = load_dataset(args)
    pixels = collect_supervision(records)
    sigma, coeff = train_constant_field(pixels, args)
    coeff = coeff / BASIS0
    asset = build_asset_dict(args, sigma=sigma, coeff=coeff)
    asset_path = os.path.join(args.out_dir, "asset")
    write_asset(asset, asset_path)
    ckpt_path = os.path.join(args.out_dir, "checkpoint.json")
    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump({
            "sigma": sigma,
            "coeff": coeff.tolist(),
            "sh_deg": args.sh_deg,
            "aabb": args.aabb,
        }, f, indent=2)
    print(f"Training complete. Asset written to {asset_path}")


if __name__ == "__main__":
    main()


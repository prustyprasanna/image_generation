#!/usr/bin/env python3
"""Hybrid AI Image Generation & Validation Algorithm (HIGVA).

HIGVA is a self-evaluating image synthesis pipeline:
1) Generate an image from a prompt + latent seed.
2) Detect realism/artifacts using measurable heuristics.
3) Feed metrics back into the generator parameters.
4) Iterate until realism target is reached.

The implementation is dependency-light (stdlib only) and writes PPM images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

Pixel = Tuple[int, int, int]
Image = List[List[Pixel]]


@dataclass
class GenerationParams:
    width: int = 256
    height: int = 256
    cfg_scale: float = 7.5
    denoise_strength: float = 0.35
    palette_smoothness: float = 0.55
    detail_boost: float = 0.45


@dataclass
class DetectionMetrics:
    score: float
    entropy: float
    edge_continuity: float
    saturation_balance: float
    blockiness_penalty: float


@dataclass
class IterationReport:
    iteration: int
    params: GenerationParams
    metrics: DetectionMetrics
    image_path: str


class DeterministicRNG:
    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def rand(self) -> float:
        self.state ^= (self.state << 13) & 0xFFFFFFFF
        self.state ^= (self.state >> 17) & 0xFFFFFFFF
        self.state ^= (self.state << 5) & 0xFFFFFFFF
        return (self.state & 0xFFFFFFFF) / 0xFFFFFFFF


def prompt_seed(prompt: str, seed: int) -> int:
    digest = hashlib.sha256(f"{prompt}:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


class HIGVA:
    def __init__(self, prompt: str, seed: int, out_dir: Path):
        self.prompt = prompt
        self.seed = seed
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def generate(self, params: GenerationParams, iteration: int) -> Image:
        """Synthetic text-guided generator with tunable realism controls."""
        latent_seed = prompt_seed(self.prompt, self.seed)
        rng = DeterministicRNG(latent_seed)

        # Prompt-conditioned global color anchors.
        phash = hashlib.md5(self.prompt.encode("utf-8")).digest()
        anchor_r, anchor_g, anchor_b = phash[0], phash[5], phash[10]

        image: Image = []
        for y in range(params.height):
            row: List[Pixel] = []
            yn = y / max(params.height - 1, 1)
            for x in range(params.width):
                xn = x / max(params.width - 1, 1)

                wave = 0.5 + 0.5 * math.sin((xn * 10 + yn * 7) * params.cfg_scale)
                texture = (rng.rand() - 0.5) * (1.0 - params.denoise_strength)
                structure = 0.5 + 0.5 * math.cos((xn * 4.2 - yn * 5.1) * (1 + params.detail_boost))

                base = (0.5 * wave + 0.5 * structure + texture)
                base = max(0.0, min(1.0, base))

                smooth = params.palette_smoothness
                r = int(max(0, min(255, (base * 255) * (1 - smooth) + anchor_r * smooth)))
                g = int(max(0, min(255, (base * 255) * (1 - smooth) + anchor_g * smooth)))
                b = int(max(0, min(255, (base * 255) * (1 - smooth) + anchor_b * smooth)))
                row.append((r, g, b))
            image.append(row)

        return box_blur(image, radius=max(1, int(3 * params.denoise_strength)))

    def detect(self, image: Image) -> DetectionMetrics:
        lum = luminance_map(image)
        entropy = histogram_entropy(lum)
        edge_cont = edge_continuity(lum)
        sat_balance = saturation_balance(image)
        blockiness = blockiness_penalty(lum)

        # Weighted realism score [0, 100].
        raw = (
            entropy * 0.30
            + edge_cont * 0.35
            + sat_balance * 0.25
            + (1.0 - blockiness) * 0.10
        )
        score = max(0.0, min(100.0, raw * 100))

        return DetectionMetrics(
            score=score,
            entropy=entropy,
            edge_continuity=edge_cont,
            saturation_balance=sat_balance,
            blockiness_penalty=blockiness,
        )

    def improve(self, params: GenerationParams, metrics: DetectionMetrics) -> GenerationParams:
        """Feedback controller that adjusts synthesis hyperparameters."""
        next_params = GenerationParams(**asdict(params))

        if metrics.entropy < 0.70:
            next_params.detail_boost = min(1.2, next_params.detail_boost + 0.08)
        else:
            next_params.detail_boost = max(0.25, next_params.detail_boost - 0.03)

        if metrics.edge_continuity < 0.62:
            next_params.cfg_scale = max(5.0, next_params.cfg_scale - 0.25)
            next_params.detail_boost = min(1.2, next_params.detail_boost + 0.06)
        else:
            next_params.cfg_scale = min(12.0, next_params.cfg_scale + 0.15)

        if metrics.saturation_balance < 0.45:
            next_params.palette_smoothness = min(0.82, next_params.palette_smoothness + 0.03)
        else:
            next_params.palette_smoothness = max(0.35, next_params.palette_smoothness - 0.03)

        if metrics.blockiness_penalty > 0.35:
            next_params.denoise_strength = min(0.78, next_params.denoise_strength + 0.06)
        else:
            next_params.denoise_strength = max(0.20, next_params.denoise_strength - 0.02)

        return next_params

    def run(self, target_score: float, max_iters: int, params: GenerationParams) -> List[IterationReport]:
        reports: List[IterationReport] = []
        current = params

        for i in range(1, max_iters + 1):
            img = self.generate(current, i)
            metrics = self.detect(img)
            image_path = self.out_dir / f"higva_iter_{i:02d}.ppm"
            write_ppm(image_path, img)
            reports.append(
                IterationReport(
                    iteration=i,
                    params=GenerationParams(**asdict(current)),
                    metrics=metrics,
                    image_path=str(image_path),
                )
            )

            if metrics.score >= target_score:
                break
            current = self.improve(current, metrics)

        return reports


def box_blur(image: Image, radius: int = 1) -> Image:
    h, w = len(image), len(image[0])
    result: Image = [[(0, 0, 0) for _ in range(w)] for _ in range(h)]
    for y in range(h):
        y0, y1 = max(0, y - radius), min(h - 1, y + radius)
        for x in range(w):
            x0, x1 = max(0, x - radius), min(w - 1, x + radius)
            count = 0
            rs = gs = bs = 0
            for yy in range(y0, y1 + 1):
                for xx in range(x0, x1 + 1):
                    r, g, b = image[yy][xx]
                    rs += r
                    gs += g
                    bs += b
                    count += 1
            result[y][x] = (rs // count, gs // count, bs // count)
    return result


def luminance_map(image: Image) -> List[List[int]]:
    return [
        [int(0.2126 * r + 0.7152 * g + 0.0722 * b) for (r, g, b) in row]
        for row in image
    ]


def histogram_entropy(lum: Sequence[Sequence[int]]) -> float:
    hist = [0] * 256
    total = 0
    for row in lum:
        for v in row:
            hist[v] += 1
            total += 1
    ent = 0.0
    for c in hist:
        if c:
            p = c / total
            ent -= p * math.log2(p)
    return min(1.0, ent / 8.0)


def edge_continuity(lum: Sequence[Sequence[int]]) -> float:
    h, w = len(lum), len(lum[0])
    strong = 0
    connected = 0
    threshold = 14
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            gx = abs(lum[y][x + 1] - lum[y][x - 1])
            gy = abs(lum[y + 1][x] - lum[y - 1][x])
            mag = gx + gy
            if mag > threshold:
                strong += 1
                # Edge is continuous if one of 4-neighbors also strong.
                n = [
                    abs(lum[y][x + 1] - lum[y][x]),
                    abs(lum[y][x] - lum[y][x - 1]),
                    abs(lum[y + 1][x] - lum[y][x]),
                    abs(lum[y][x] - lum[y - 1][x]),
                ]
                if any(v > threshold for v in n):
                    connected += 1
    if strong == 0:
        return 0.0
    return min(1.0, connected / strong)


def saturation_balance(image: Image) -> float:
    sats = []
    for row in image:
        for r, g, b in row:
            mx = max(r, g, b)
            mn = min(r, g, b)
            if mx == 0:
                sats.append(0.0)
            else:
                sats.append((mx - mn) / mx)

    mean = sum(sats) / len(sats)
    var = sum((s - mean) ** 2 for s in sats) / len(sats)
    std = math.sqrt(var)

    # Best around moderate mean saturation with low variance.
    mean_term = 1.0 - min(1.0, abs(mean - 0.45) / 0.45)
    var_term = 1.0 - min(1.0, std / 0.35)
    return max(0.0, min(1.0, 0.65 * mean_term + 0.35 * var_term))


def blockiness_penalty(lum: Sequence[Sequence[int]], block: int = 8) -> float:
    h, w = len(lum), len(lum[0])
    cuts = []
    for y in range(block, h, block):
        diff = 0
        for x in range(w):
            diff += abs(lum[y][x] - lum[y - 1][x])
        cuts.append(diff / w)
    for x in range(block, w, block):
        diff = 0
        for y in range(h):
            diff += abs(lum[y][x] - lum[y][x - 1])
        cuts.append(diff / h)

    if not cuts:
        return 0.0
    avg = sum(cuts) / len(cuts)
    return max(0.0, min(1.0, avg / 30.0))


def write_ppm(path: Path, image: Image) -> None:
    h, w = len(image), len(image[0])
    with path.open("w", encoding="utf-8") as f:
        f.write(f"P3\n{w} {h}\n255\n")
        for row in image:
            f.write(" ".join(f"{r} {g} {b}" for r, g, b in row) + "\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run HIGVA image generation + validation pipeline")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--target-score", type=float, default=78.0)
    p.add_argument("--max-iters", type=int, default=6)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--report", type=Path, default=Path("outputs/higva_report.json"))
    return p


def main() -> None:
    args = build_parser().parse_args()
    params = GenerationParams(width=args.width, height=args.height)

    engine = HIGVA(prompt=args.prompt, seed=args.seed, out_dir=args.out_dir)
    reports = engine.run(target_score=args.target_score, max_iters=args.max_iters, params=params)

    payload: Dict[str, object] = {
        "prompt": args.prompt,
        "seed": args.seed,
        "target_score": args.target_score,
        "iterations": [
            {
                "iteration": r.iteration,
                "params": asdict(r.params),
                "metrics": asdict(r.metrics),
                "image_path": r.image_path,
            }
            for r in reports
        ],
        "final_score": reports[-1].metrics.score if reports else 0.0,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

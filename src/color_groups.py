"""
color_groups.py
===============
Agrupamento de Pokemons por paleta dominante no espaco AB.

O calculo usa apenas pixels cromaticos confiaveis do foreground: ignora contorno
escuro, highlights quase brancos/cinzas e pixels de baixa saturacao. Isso evita
que a media global jogue Pokemons multicoloridos para ``neutral``.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np


COLOR_GROUPS = [
    "blue",
    "pink",
    "red",
    "green",
    "yellow",
    "purple",
    "orange_brown",
    "neutral",
]

COLOR_GROUP_TO_ID = {name: idx for idx, name in enumerate(COLOR_GROUPS)}
COLOR_GROUP_ID_TO_NAME = {idx: name for name, idx in COLOR_GROUP_TO_ID.items()}

COLOR_PROTOTYPES = {
    "blue": (0.05, -0.45),
    "pink": (0.45, -0.10),
    "red": (0.55, 0.20),
    "green": (-0.35, 0.20),
    "yellow": (-0.05, 0.55),
    "purple": (0.35, -0.35),
    "orange_brown": (0.25, 0.35),
    "neutral": (0.00, 0.00),
}

NEUTRAL_RADIUS = 0.08
MANIFEST_NAME = "color_groups.csv"
CHROMA_MIN = 0.12
LUMA_MIN = -0.85
LUMA_MAX = 0.92
PALETTE_BINS = 16
MAX_DOMINANT_COLORS = 3
MIN_PALETTE_RATIO = 0.08


def classify_color_group(mean_a: float, mean_b: float) -> str:
    """Classifica a cor dominante media pelo prototipo AB mais proximo."""
    if math.sqrt(mean_a ** 2 + mean_b ** 2) < NEUTRAL_RADIUS:
        return "neutral"

    best_group = "neutral"
    best_distance = float("inf")
    for group, (proto_a, proto_b) in COLOR_PROTOTYPES.items():
        distance = (mean_a - proto_a) ** 2 + (mean_b - proto_b) ** 2
        if distance < best_distance:
            best_group = group
            best_distance = distance
    return best_group


def _normalize_ab_shape(AB: np.ndarray) -> np.ndarray:
    """Retorna AB no formato H x W x 2."""
    AB = np.asarray(AB, dtype=np.float32)
    if AB.ndim != 3:
        raise ValueError(f"AB deve ter 3 dimensoes, recebido shape={AB.shape}")
    if AB.shape[0] == 2:
        return np.moveaxis(AB, 0, -1)
    if AB.shape[-1] == 2:
        return AB
    raise ValueError(f"AB deve ter canal AB no eixo 0 ou -1, recebido shape={AB.shape}")


def _normalize_luma_shape(L: np.ndarray | None) -> np.ndarray | None:
    if L is None:
        return None
    L = np.asarray(L, dtype=np.float32)
    if L.ndim == 3:
        if L.shape[0] == 1:
            return L[0]
        if L.shape[-1] == 1:
            return L[:, :, 0]
    return L


def select_chromatic_pixels(
    AB: np.ndarray,
    mask: np.ndarray,
    L: np.ndarray | None = None,
    chroma_min: float = CHROMA_MIN,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Seleciona pixels AB cromaticos e confiaveis para estimar a paleta."""
    AB_hw = _normalize_ab_shape(AB)
    foreground = np.asarray(mask).astype(bool)
    luma = _normalize_luma_shape(L)

    chroma = np.sqrt(np.sum(AB_hw ** 2, axis=-1))
    valid = foreground & (chroma >= chroma_min)
    if luma is not None and luma.shape == foreground.shape:
        valid &= (luma > LUMA_MIN) & (luma < LUMA_MAX)

    foreground_count = int(foreground.sum())
    chromatic_count = int(valid.sum())
    if int(valid.sum()) == 0:
        valid = foreground.copy()

    pixels = AB_hw[valid]
    chromatic_ratio = float(chromatic_count / foreground_count) if foreground_count else 0.0
    return pixels.astype(np.float32), valid, chromatic_ratio


def dominant_palette_from_arrays(
    AB: np.ndarray,
    mask: np.ndarray,
    L: np.ndarray | None = None,
    max_colors: int = MAX_DOMINANT_COLORS,
    bins: int = PALETTE_BINS,
) -> list[dict]:
    """Extrai ate ``max_colors`` cores dominantes por histograma 2D em AB."""
    pixels, _, chromatic_ratio = select_chromatic_pixels(AB, mask, L=L)
    if pixels.size == 0:
        return [{
            "mean_a": 0.0,
            "mean_b": 0.0,
            "ratio": 0.0,
            "color_group": "neutral",
            "chromatic_ratio": 0.0,
        }]

    hist, a_edges, b_edges = np.histogram2d(
        pixels[:, 0],
        pixels[:, 1],
        bins=bins,
        range=[[-1.0, 1.0], [-1.0, 1.0]],
    )
    total = float(hist.sum())
    if total <= 0:
        mean_ab = pixels.mean(axis=0)
        group = classify_color_group(float(mean_ab[0]), float(mean_ab[1]))
        return [{
            "mean_a": float(mean_ab[0]),
            "mean_b": float(mean_ab[1]),
            "ratio": 1.0,
            "color_group": group,
            "chromatic_ratio": chromatic_ratio,
        }]

    grouped_bins: dict[str, dict] = {}
    for flat_idx in np.flatnonzero(hist.ravel()):
        count = float(hist.ravel()[flat_idx])
        if count <= 0:
            continue

        a_bin, b_bin = np.unravel_index(flat_idx, hist.shape)
        in_bin = (
            (pixels[:, 0] >= a_edges[a_bin]) &
            (pixels[:, 0] <= a_edges[a_bin + 1]) &
            (pixels[:, 1] >= b_edges[b_bin]) &
            (pixels[:, 1] <= b_edges[b_bin + 1])
        )
        bin_pixels = pixels[in_bin]
        if bin_pixels.size == 0:
            mean_ab = np.array([
                (a_edges[a_bin] + a_edges[a_bin + 1]) / 2.0,
                (b_edges[b_bin] + b_edges[b_bin + 1]) / 2.0,
            ], dtype=np.float32)
        else:
            mean_ab = bin_pixels.mean(axis=0)

        group = classify_color_group(float(mean_ab[0]), float(mean_ab[1]))
        bucket = grouped_bins.setdefault(
            group,
            {"count": 0.0, "sum_a": 0.0, "sum_b": 0.0},
        )
        bucket["count"] += count
        bucket["sum_a"] += float(mean_ab[0]) * count
        bucket["sum_b"] += float(mean_ab[1]) * count

    palette = []
    grouped_items = sorted(grouped_bins.items(), key=lambda item: item[1]["count"], reverse=True)
    for group, bucket in grouped_items:
        ratio = float(bucket["count"] / total) if total else 0.0
        if ratio < MIN_PALETTE_RATIO and palette:
            break
        mean_a = float(bucket["sum_a"] / bucket["count"]) if bucket["count"] else 0.0
        mean_b = float(bucket["sum_b"] / bucket["count"]) if bucket["count"] else 0.0
        palette.append({
            "mean_a": mean_a,
            "mean_b": mean_b,
            "ratio": ratio,
            "color_group": group,
            "chromatic_ratio": chromatic_ratio,
        })
        if len(palette) >= max_colors:
            break

    if not palette:
        mean_ab = pixels.mean(axis=0)
        group = classify_color_group(float(mean_ab[0]), float(mean_ab[1]))
        palette.append({
            "mean_a": float(mean_ab[0]),
            "mean_b": float(mean_ab[1]),
            "ratio": 1.0,
            "color_group": group,
            "chromatic_ratio": chromatic_ratio,
        })
    return palette


def compute_color_group_from_arrays(AB: np.ndarray, mask: np.ndarray, L: np.ndarray | None = None) -> dict:
    """Calcula grupo pela principal cor da paleta cromatica dominante."""
    foreground = mask.astype(bool)
    foreground_count = int(foreground.sum())
    total_pixels = int(foreground.size)
    palette = dominant_palette_from_arrays(AB, foreground, L=L)
    primary = palette[0]
    mean_a = float(primary["mean_a"])
    mean_b = float(primary["mean_b"])
    color_group = primary["color_group"]
    foreground_ratio = foreground_count / total_pixels if total_pixels else 0.0
    chromatic_ratio = float(primary.get("chromatic_ratio", 0.0))
    dominant_colors = "|".join(
        f"{item['color_group']}:{item['ratio']:.4f}" for item in palette
    )

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "color_group": color_group,
        "color_group_id": COLOR_GROUP_TO_ID[color_group],
        "foreground_ratio": foreground_ratio,
        "chromatic_ratio": chromatic_ratio,
        "palette_size": len(palette),
        "dominant_colors": dominant_colors,
        "palette": palette,
    }


def compute_color_group_for_id(data_dir: str | Path, pokemon_id: int) -> dict:
    """Carrega AB/mask de um split e calcula o grupo para um Pokemon."""
    data_dir = Path(data_dir)
    AB = np.load(data_dir / "AB" / f"{pokemon_id}.npy")
    l_path = data_dir / "L" / f"{pokemon_id}.npy"
    L = np.load(l_path) if l_path.exists() else None
    mask_path = data_dir / "mask" / f"{pokemon_id}.npy"
    if mask_path.exists():
        mask = np.load(mask_path).astype(bool)
    else:
        mask = np.ones(AB.shape[1:], dtype=bool)
    return compute_color_group_from_arrays(AB, mask, L=L)


def generate_color_group_manifest(data_dir: str | Path, ids: list[int] | None = None) -> Path:
    """Gera data/{split}/color_groups.csv a partir dos arquivos AB/mask."""
    data_dir = Path(data_dir)
    if ids is None:
        ids = sorted(int(p.stem) for p in (data_dir / "AB").glob("*.npy"))

    manifest_path = data_dir / MANIFEST_NAME
    rows = []
    for pokemon_id in ids:
        info = compute_color_group_for_id(data_dir, pokemon_id)
        rows.append({
            "id": pokemon_id,
            "mean_a": f"{info['mean_a']:.8f}",
            "mean_b": f"{info['mean_b']:.8f}",
            "color_group": info["color_group"],
            "foreground_ratio": f"{info['foreground_ratio']:.8f}",
            "chromatic_ratio": f"{info['chromatic_ratio']:.8f}",
            "palette_size": info["palette_size"],
            "dominant_colors": info["dominant_colors"],
        })

    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "id", "mean_a", "mean_b", "color_group", "foreground_ratio",
            "chromatic_ratio", "palette_size", "dominant_colors",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return manifest_path


def load_color_group_manifest(data_dir: str | Path) -> dict[int, dict]:
    """Le o manifesto, se existir. Retorna dict indexado por id."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return {}

    records = {}
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pokemon_id = int(row["id"])
            color_group = row["color_group"]
            records[pokemon_id] = {
                "mean_a": float(row["mean_a"]),
                "mean_b": float(row["mean_b"]),
                "color_group": color_group,
                "color_group_id": COLOR_GROUP_TO_ID[color_group],
                "foreground_ratio": float(row["foreground_ratio"]),
                "chromatic_ratio": float(row.get("chromatic_ratio", 0.0)),
                "palette_size": int(row.get("palette_size", 1)),
                "dominant_colors": row.get("dominant_colors", color_group),
            }
    return records


def count_color_groups(group_ids: list[int]) -> Counter:
    """Conta grupos e preserva os nomes legiveis."""
    return Counter(COLOR_GROUP_ID_TO_NAME[group_id] for group_id in group_ids)


def print_color_group_counts(group_ids: list[int], prefix: str = "  ") -> None:
    counts = count_color_groups(group_ids)
    print(f"{prefix}Distribuicao por grupo de cor:")
    for group in COLOR_GROUPS:
        print(f"{prefix}  {group:13s}: {counts.get(group, 0)}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    for split in ("train", "test"):
        data_dir = project_root / "data" / split
        manifest = generate_color_group_manifest(data_dir)
        records = load_color_group_manifest(data_dir)
        group_ids = [r["color_group_id"] for r in records.values()]
        print(f"\n{split}: {manifest}")
        print_color_group_counts(group_ids)

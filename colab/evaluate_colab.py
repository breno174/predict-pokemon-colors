"""
evaluate_colab.py -- Versao GPU (Google Colab)
================================================
Avaliacao dos Pokemons de teste (#1-#151) usando GPU.
Detecta automaticamente versao do modelo (V1/V2).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from model      import ColorizationNet, ColorizationNetV2
from dataset    import PokemonDataset
from color_bins import bin_logits_to_ab_torch, N_BINS
from color_groups import COLOR_GROUPS
from utils      import (
    tensor_to_bgr,
    save_comparison_grid,
    save_predicted_image,
    compute_mse,
    compute_psnr,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPRITES_DIR  = PROJECT_ROOT / "sprites" / "sprites" / "pokemon"
DATA_DIR     = PROJECT_ROOT / "data"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
PRED_DIR     = OUTPUT_DIR / "predictions"
PLOT_DIR     = OUTPUT_DIR / "plots"


def load_original_bgr(pokemon_id: int) -> np.ndarray | None:
    sprite_path = SPRITES_DIR / f"{pokemon_id}.png"
    if not sprite_path.exists():
        return None
    img = cv2.imread(str(sprite_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:
        return img
    if img.shape[2] == 4:
        bgr   = img[:, :, :3].astype(np.float32)
        alpha = img[:, :,  3].astype(np.float32) / 255.0
        white = np.ones_like(bgr) * 255.0
        composed = alpha[..., np.newaxis] * bgr + (1.0 - alpha[..., np.newaxis]) * white
        return composed.astype(np.uint8)
    return None


def save_group_metrics(metrics: list[dict], output_dir: Path):
    if not metrics:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "metricas_por_grupo.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("color_group,count,mean_mse,mean_psnr\n")
        for group in COLOR_GROUPS:
            group_metrics = [m for m in metrics if m.get("color_group") == group]
            if not group_metrics:
                continue
            mse_values = [m["mse"] for m in group_metrics]
            psnr_values = [m["psnr"] for m in group_metrics if m["psnr"] != float("inf")]
            avg_mse = float(np.mean(mse_values))
            avg_psnr = float(np.mean(psnr_values)) if psnr_values else float("inf")
            f.write(f"{group},{len(group_metrics)},{avg_mse:.4f},{avg_psnr:.4f}\n")
    return path


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Dispositivo: {device}")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"ERRO: Checkpoint nao encontrado: {ckpt_path}")
        sys.exit(1)

    checkpoint    = torch.load(ckpt_path, map_location=device)
    saved_args    = checkpoint.get("args", {})
    model_version = checkpoint.get("model_version", "v1")

    print(f"  Versao: {model_version}")

    if model_version == "v2":
        base_ch  = saved_args.get("base_ch", args.base_ch)
        num_bins = saved_args.get("num_bins", args.n_bins ** 2)
        model = ColorizationNetV2(base_ch=base_ch, num_bins=num_bins).to(device)
    else:
        base_ch = saved_args.get("base_ch", args.base_ch)
        model = ColorizationNet(base_ch=base_ch).to(device)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"  Modelo: {ckpt_path.name}  |  Epoca: {checkpoint.get('epoch')}  |  Loss: {checkpoint.get('loss', float('nan')):.6f}")

    if model_version == "v2":
        print(f"  Temperatura: {args.temperature}")

    test_dataset = PokemonDataset(DATA_DIR / "test", augment=False)
    print(f"  Pokemons de teste: {len(test_dataset)}")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = []

    with torch.no_grad():
        for sample in test_dataset:
            pid    = sample["id"]
            color_group = sample.get("color_group", "unknown")
            L_t    = sample["L"].unsqueeze(0).to(device)

            if model_version == "v2":
                logits = model(L_t)
                pred_AB = bin_logits_to_ab_torch(
                    logits, temperature=args.temperature
                ).squeeze(0).cpu()
            else:
                pred_AB = model(L_t).squeeze(0).cpu()

            if "mask" in sample:
                pred_AB[:, ~sample["mask"]] = 0.0

            predicted_bgr = tensor_to_bgr(sample["L"], pred_AB)
            save_predicted_image(pid, predicted_bgr, PRED_DIR)

            original_bgr = load_original_bgr(pid)
            if original_bgr is not None:
                save_comparison_grid(pid, original_bgr, predicted_bgr, PRED_DIR)
                mse  = compute_mse(predicted_bgr, original_bgr)
                psnr = compute_psnr(predicted_bgr, original_bgr)
                metrics.append({"id": pid, "mse": mse, "psnr": psnr, "color_group": color_group})
                print(f"  #{pid:4d}  {color_group:13s}  MSE: {mse:8.3f}  PSNR: {psnr:.2f} dB")

    if metrics:
        avg_mse  = np.mean([m["mse"]  for m in metrics])
        avg_psnr = np.mean([m["psnr"] for m in metrics if m["psnr"] != float("inf")])
        print(f"\n  Media MSE : {avg_mse:.3f}")
        print(f"  Media PSNR: {avg_psnr:.2f} dB")

        metrics_path = PLOT_DIR / "metricas.txt"
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("id,mse,psnr\n")
            for m in metrics:
                f.write(f"{m['id']},{m['mse']:.4f},{m['psnr']:.4f}\n")
            f.write(f"\nMedia MSE : {avg_mse:.4f}\n")
            f.write(f"Media PSNR: {avg_psnr:.4f}\n")

        group_metrics_path = save_group_metrics(metrics, PLOT_DIR)
        if group_metrics_path is not None:
            print(f"  Metricas por grupo: {group_metrics_path}")

    print(f"\nAvaliacao concluida! Predicoes em: {PRED_DIR}")


def parse_args():
    default_ckpt = str(PROJECT_ROOT / "outputs" / "checkpoints" / "best_model.pth")
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  type=str,   default=default_ckpt)
    parser.add_argument("--base_ch",     type=int,   default=64)
    parser.add_argument("--n_bins",      type=int,   default=N_BINS)
    parser.add_argument("--temperature", type=float, default=0.38)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())

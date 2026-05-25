"""
evaluate_colab.py  —  Versão GPU (Google Colab)
================================================
Avaliação dos Pokémons de teste (#1–#151) usando GPU.
Funcionalidade idêntica ao src/evaluate.py, mas com device=cuda.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from model   import ColorizationNet
from dataset import PokemonDataset
from utils   import (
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


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Dispositivo: {device}")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"ERRO: Checkpoint nao encontrado: {ckpt_path}")
        sys.exit(1)

    checkpoint = torch.load(ckpt_path, map_location=device)
    
    saved_args = checkpoint.get("args", {})
    base_ch = saved_args.get("base_ch", args.base_ch)
    
    model = ColorizationNet(base_ch=base_ch).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"  Modelo: {ckpt_path.name}  |  Época: {checkpoint.get('epoch')}  |  Loss: {checkpoint.get('loss', float('nan')):.6f}")

    test_dataset = PokemonDataset(DATA_DIR / "test", augment=False)
    print(f"  Pokémons de teste: {len(test_dataset)}")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = []

    with torch.no_grad():
        for sample in test_dataset:
            pokemon_id     = sample["id"]
            L_tensor       = sample["L"].unsqueeze(0).to(device)
            pred_AB_tensor = model(L_tensor).squeeze(0).cpu()
            predicted_bgr  = tensor_to_bgr(sample["L"], pred_AB_tensor)

            save_predicted_image(pokemon_id, predicted_bgr, PRED_DIR)

            original_bgr = load_original_bgr(pokemon_id)
            if original_bgr is not None:
                save_comparison_grid(pokemon_id, original_bgr, predicted_bgr, PRED_DIR)
                mse  = compute_mse(predicted_bgr,  original_bgr)
                psnr = compute_psnr(predicted_bgr, original_bgr)
                metrics.append({"id": pokemon_id, "mse": mse, "psnr": psnr})
                print(f"  #{pokemon_id:4d}  MSE: {mse:8.3f}  PSNR: {psnr:.2f} dB")

    if metrics:
        avg_mse  = np.mean([m["mse"]  for m in metrics])
        avg_psnr = np.mean([m["psnr"] for m in metrics if m["psnr"] != float("inf")])
        print(f"\n  Média MSE : {avg_mse:.3f}")
        print(f"  Média PSNR: {avg_psnr:.2f} dB")

        metrics_path = PLOT_DIR / "metricas.txt"
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("id,mse,psnr\n")
            for m in metrics:
                f.write(f"{m['id']},{m['mse']:.4f},{m['psnr']:.4f}\n")
            f.write(f"\nMédia MSE : {avg_mse:.4f}\n")
            f.write(f"Média PSNR: {avg_psnr:.4f}\n")

    print(f"\nAvaliacao concluida! Predicoes em: {PRED_DIR}")


def parse_args():
    default_ckpt = str(PROJECT_ROOT / "outputs" / "checkpoints" / "best_model.pth")
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=default_ckpt)
    parser.add_argument("--base_ch",    type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())

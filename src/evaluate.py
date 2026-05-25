"""
evaluate.py  —  Versão CPU
===========================
Carrega o melhor modelo treinado e coloriza os Pokémons de teste (#1–#151).

Uso:
    python src/evaluate.py [--checkpoint caminho/para/modelo.pth] [--base_ch N]

Saídas:
    outputs/predictions/{id}.png           — imagem colorida prevista
    outputs/predictions/{id}_comparacao.png — grade Original | Grayscale | Colorizado
    outputs/plots/metricas.txt             — MSE e PSNR por Pokémon
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model   import ColorizationNet
from dataset import PokemonDataset
from utils   import (
    tensor_to_bgr,
    save_comparison_grid,
    save_predicted_image,
    compute_mse,
    compute_psnr,
)

# =============================================================================
# Configuração
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPRITES_DIR  = PROJECT_ROOT / "sprites" / "sprites" / "pokemon"
DATA_DIR     = PROJECT_ROOT / "data"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
PRED_DIR     = OUTPUT_DIR / "predictions"
PLOT_DIR     = OUTPUT_DIR / "plots"


def load_original_bgr(pokemon_id: int) -> np.ndarray | None:
    """Carrega o sprite original e compõe sobre fundo branco (mesmo que preprocess.py)."""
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
    device = torch.device("cpu")

    # ── Carregar modelo ───────────────────────────────────────────────────────
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"ERRO: Checkpoint nao encontrado: {ckpt_path}")
        print("   Execute 'python src/train.py' primeiro.")
        sys.exit(1)

    checkpoint = torch.load(ckpt_path, map_location=device)
    
    # Tenta obter a configuração 'base_ch' original salva no checkpoint.
    # Caso não exista (modelos antigos), usa o valor passado por argumento.
    saved_args = checkpoint.get("args", {})
    base_ch = saved_args.get("base_ch", args.base_ch)
    
    model = ColorizationNet(base_ch=base_ch).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    epoch_saved = checkpoint.get("epoch", "?")
    loss_saved  = checkpoint.get("loss",  float("nan"))
    print(f"  Modelo carregado: {ckpt_path.name}")
    print(f"  Época: {epoch_saved}  |  Loss: {loss_saved:.6f}")

    # ── Dataset de teste ──────────────────────────────────────────────────────
    test_dataset = PokemonDataset(DATA_DIR / "test", augment=False)
    print(f"  Pokémons de teste: {len(test_dataset)}")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Avaliação ─────────────────────────────────────────────────────────────
    metrics = []
    print(f"\n{'='*55}")
    print(f"  Gerando colorizações...")
    print(f"{'='*55}")

    with torch.no_grad():
        for sample in test_dataset:
            pokemon_id = sample["id"]
            L_tensor   = sample["L"].unsqueeze(0).to(device)   # (1, 1, H, W)
            AB_tensor  = sample["AB"]                           # (2, H, W)

            # Forward
            pred_AB_tensor = model(L_tensor).squeeze(0)        # (2, H, W)

            # Reconstruir imagem colorida
            predicted_bgr = tensor_to_bgr(sample["L"], pred_AB_tensor)

            # Salvar resultado
            save_predicted_image(pokemon_id, predicted_bgr, PRED_DIR)

            # Imagem original para comparação
            original_bgr = load_original_bgr(pokemon_id)
            if original_bgr is not None:
                save_comparison_grid(
                    pokemon_id=pokemon_id,
                    original_bgr=original_bgr,
                    predicted_bgr=predicted_bgr,
                    output_dir=PRED_DIR,
                )

                # Métricas
                mse  = compute_mse(predicted_bgr,  original_bgr)
                psnr = compute_psnr(predicted_bgr, original_bgr)
                metrics.append({"id": pokemon_id, "mse": mse, "psnr": psnr})
                print(f"  #{pokemon_id:4d}  MSE: {mse:8.3f}  PSNR: {psnr:.2f} dB")

    # ── Resumo das métricas ───────────────────────────────────────────────────
    if metrics:
        mse_values  = [m["mse"]  for m in metrics]
        psnr_values = [m["psnr"] for m in metrics if m["psnr"] != float("inf")]

        avg_mse  = np.mean(mse_values)
        avg_psnr = np.mean(psnr_values)

        print(f"\n{'='*55}")
        print(f"  Média MSE  : {avg_mse:.3f}")
        print(f"  Média PSNR : {avg_psnr:.2f} dB")

        # Salvar métricas em arquivo texto
        metrics_path = PLOT_DIR / "metricas.txt"
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("id,mse,psnr\n")
            for m in metrics:
                f.write(f"{m['id']},{m['mse']:.4f},{m['psnr']:.4f}\n")
            f.write(f"\nMédia MSE : {avg_mse:.4f}\n")
            f.write(f"Média PSNR: {avg_psnr:.4f}\n")

        print(f"  Métricas salvas em: {metrics_path}")

    print(f"\nAvaliacao concluida!")
    print(f"   Predições em: {PRED_DIR}")


# =============================================================================
# Ponto de entrada
# =============================================================================

def parse_args():
    default_ckpt = str(PROJECT_ROOT / "outputs" / "checkpoints" / "best_model.pth")
    parser = argparse.ArgumentParser(description="Avaliação CPU — Colorização de Pokémons")
    parser.add_argument("--checkpoint", type=str, default=default_ckpt, help="Caminho do checkpoint .pth")
    parser.add_argument("--base_ch",    type=int, default=32,            help="Filtros base do encoder (deve ser igual ao usado no treino)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)

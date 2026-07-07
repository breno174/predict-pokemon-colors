"""
evaluate.py -- Versao CPU
===========================
Carrega o melhor modelo treinado e coloriza os Pokemons de teste (#1-#151).
Detecta automaticamente a versao do modelo (V1 regressao / V2 classificacao).

Uso:
    python src/evaluate.py [--checkpoint PATH] [--temperature T]

Saidas:
    outputs/predictions/{id}.png
    outputs/predictions/{id}_comparacao.png
    outputs/plots/metricas.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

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

# =============================================================================
# Configuracao
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPRITES_DIR  = PROJECT_ROOT / "sprites" / "sprites" / "pokemon"
DATA_DIR     = PROJECT_ROOT / "data"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
PRED_DIR     = OUTPUT_DIR / "predictions"
PLOT_DIR     = OUTPUT_DIR / "plots"


def load_original_bgr(pokemon_id: int) -> np.ndarray | None:
    """Carrega o sprite original e compoe sobre fundo branco."""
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
    """Salva metricas agregadas por grupo de cor."""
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
    device = torch.device("cpu")

    # -- Carregar checkpoint --
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"ERRO: Checkpoint nao encontrado: {ckpt_path}")
        print("   Execute 'python src/train.py' primeiro.")
        sys.exit(1)

    checkpoint = torch.load(ckpt_path, map_location=device)
    saved_args    = checkpoint.get("args", {})
    model_version = checkpoint.get("model_version", "v1")

    print(f"  Versao do modelo: {model_version}")

    # -- Instanciar modelo de acordo com a versao --
    if model_version == "v2":
        base_ch  = saved_args.get("base_ch", args.base_ch)
        num_bins = saved_args.get("num_bins", args.n_bins ** 2)
        model = ColorizationNetV2(base_ch=base_ch, num_bins=num_bins).to(device)
        print(f"  ColorizationNetV2: base_ch={base_ch}, num_bins={num_bins}")
    else:
        base_ch = saved_args.get("base_ch", args.base_ch)
        model = ColorizationNet(base_ch=base_ch).to(device)
        print(f"  ColorizationNet (V1): base_ch={base_ch}")

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    epoch_saved = checkpoint.get("epoch", "?")
    loss_saved  = checkpoint.get("loss",  float("nan"))
    print(f"  Modelo carregado: {ckpt_path.name}")
    print(f"  Epoca: {epoch_saved}  |  Loss: {loss_saved:.6f}")

    if model_version == "v2":
        print(f"  Temperatura: {args.temperature}")

    # -- Dataset de teste --
    test_dataset = PokemonDataset(DATA_DIR / "test", augment=False)
    print(f"  Pokemons de teste: {len(test_dataset)}")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # -- Avaliacao --
    metrics = []
    print(f"\n{'='*55}")
    print(f"  Gerando colorizacoes...")
    print(f"{'='*55}")

    with torch.no_grad():
        for sample in test_dataset:
            pokemon_id = sample["id"]
            color_group = sample.get("color_group", "unknown")
            L_tensor   = sample["L"].unsqueeze(0).to(device)   # (1, 1, H, W)

            if model_version == "v2":
                # V2: logits -> softmax com temperatura -> AB
                logits = model(L_tensor)                        # (1, Q, H, W)
                pred_AB_tensor = bin_logits_to_ab_torch(
                    logits, temperature=args.temperature
                ).squeeze(0)                                    # (2, H, W)
            else:
                # V1: saida direta de AB
                pred_AB_tensor = model(L_tensor).squeeze(0)     # (2, H, W)

            if "mask" in sample:
                pred_AB_tensor[:, ~sample["mask"]] = 0.0

            # Reconstruir imagem colorida
            predicted_bgr = tensor_to_bgr(sample["L"], pred_AB_tensor)

            # Salvar resultado
            save_predicted_image(pokemon_id, predicted_bgr, PRED_DIR)

            # Imagem original para comparacao
            original_bgr = load_original_bgr(pokemon_id)
            if original_bgr is not None:
                save_comparison_grid(
                    pokemon_id=pokemon_id,
                    original_bgr=original_bgr,
                    predicted_bgr=predicted_bgr,
                    output_dir=PRED_DIR,
                )

                # Metricas
                mse  = compute_mse(predicted_bgr,  original_bgr)
                psnr = compute_psnr(predicted_bgr, original_bgr)
                metrics.append({"id": pokemon_id, "mse": mse, "psnr": psnr, "color_group": color_group})
                print(f"  #{pokemon_id:4d}  {color_group:13s}  MSE: {mse:8.3f}  PSNR: {psnr:.2f} dB")

    # -- Resumo das metricas --
    if metrics:
        mse_values  = [m["mse"]  for m in metrics]
        psnr_values = [m["psnr"] for m in metrics if m["psnr"] != float("inf")]

        avg_mse  = np.mean(mse_values)
        avg_psnr = np.mean(psnr_values)

        print(f"\n{'='*55}")
        print(f"  Media MSE  : {avg_mse:.3f}")
        print(f"  Media PSNR : {avg_psnr:.2f} dB")

        # Salvar metricas
        metrics_path = PLOT_DIR / "metricas.txt"
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("id,mse,psnr\n")
            for m in metrics:
                f.write(f"{m['id']},{m['mse']:.4f},{m['psnr']:.4f}\n")
            f.write(f"\nMedia MSE : {avg_mse:.4f}\n")
            f.write(f"Media PSNR: {avg_psnr:.4f}\n")

        print(f"  Metricas salvas em: {metrics_path}")

        group_metrics_path = save_group_metrics(metrics, PLOT_DIR)
        if group_metrics_path is not None:
            print(f"  Metricas por grupo salvas em: {group_metrics_path}")

    print(f"\nAvaliacao concluida!")
    print(f"   Predicoes em: {PRED_DIR}")


# =============================================================================
# Ponto de entrada
# =============================================================================

def parse_args():
    default_ckpt = str(PROJECT_ROOT / "outputs" / "checkpoints" / "best_model.pth")
    parser = argparse.ArgumentParser(description="Avaliacao - Colorizacao de Pokemons")
    parser.add_argument("--checkpoint",  type=str,   default=default_ckpt)
    parser.add_argument("--base_ch",     type=int,   default=32)
    parser.add_argument("--n_bins",      type=int,   default=N_BINS)
    parser.add_argument("--temperature", type=float, default=0.38,
                        help="Temperatura do softmax (menor = cores mais vibrantes)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)

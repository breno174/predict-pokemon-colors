"""
utils.py
========
Funções auxiliares para visualização, reconstrução de imagens
e salvamento de resultados.
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")   # backend sem GUI — compatível com scripts e servidores
import matplotlib.pyplot as plt
from pathlib import Path


# =============================================================================
# Conversão de canais LAB → BGR (para salvar com OpenCV)
# =============================================================================

def lab_channels_to_bgr(L_norm: np.ndarray, AB_norm: np.ndarray) -> np.ndarray:
    """
    Reconstrói uma imagem BGR a partir dos canais normalizados L e AB.

    Parâmetros
    ----------
    L_norm  : np.ndarray, shape (H, W), dtype float32
        Canal L normalizado em [-1, 1].
    AB_norm : np.ndarray, shape (2, H, W), dtype float32
        Canais A e B normalizados em [-1, 1].

    Retorna
    -------
    bgr : np.ndarray, shape (H, W, 3), dtype uint8
    """
    # Desnormalização
    L_uint8 = ((L_norm  + 1.0) * 127.5).clip(0, 255).astype(np.uint8)   # (H, W)
    A_uint8 = ((AB_norm[0] + 1.0) * 128.0).clip(0, 255).astype(np.uint8) # (H, W)
    B_uint8 = ((AB_norm[1] + 1.0) * 128.0).clip(0, 255).astype(np.uint8) # (H, W)

    lab = cv2.merge([L_uint8, A_uint8, B_uint8])
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return bgr


def tensor_to_bgr(L_tensor, AB_tensor) -> np.ndarray:
    """
    Converte tensores PyTorch dos canais L e AB de volta para BGR (numpy uint8).

    Parâmetros
    ----------
    L_tensor  : torch.Tensor, shape (1, H, W) ou (H, W)
    AB_tensor : torch.Tensor, shape (2, H, W)

    Retorna
    -------
    bgr : np.ndarray, shape (H, W, 3), dtype uint8
    """
    L_np  = L_tensor.squeeze().cpu().numpy()          # (H, W)
    AB_np = AB_tensor.cpu().numpy()                   # (2, H, W)
    return lab_channels_to_bgr(L_np, AB_np)


# =============================================================================
# Salvar e comparar resultados
# =============================================================================

def save_comparison_grid(
    pokemon_id: int,
    original_bgr: np.ndarray,
    predicted_bgr: np.ndarray,
    output_dir: Path,
    title: str = ""
):
    """
    Salva uma grade de comparação com 3 colunas:
      Original | Grayscale (L) | Colorizado (predito)

    Parâmetros
    ----------
    pokemon_id    : int
    original_bgr  : np.ndarray, shape (H, W, 3), dtype uint8
    predicted_bgr : np.ndarray, shape (H, W, 3), dtype uint8
    output_dir    : Path — diretório onde salvar a imagem
    title         : str — título opcional do gráfico
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Grayscale: canal L da imagem original
    lab_orig  = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2LAB)
    L_only    = cv2.merge([lab_orig[:, :, 0],
                           np.full_like(lab_orig[:, :, 0], 128),
                           np.full_like(lab_orig[:, :, 0], 128)])
    gray_bgr  = cv2.cvtColor(L_only, cv2.COLOR_LAB2BGR)

    # Converte BGR → RGB para matplotlib
    original_rgb  = cv2.cvtColor(original_bgr,  cv2.COLOR_BGR2RGB)
    gray_rgb      = cv2.cvtColor(gray_bgr,       cv2.COLOR_BGR2RGB)
    predicted_rgb = cv2.cvtColor(predicted_bgr,  cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    fig.suptitle(title or f"Pokémon #{pokemon_id}", fontsize=12)

    axes[0].imshow(original_rgb);  axes[0].set_title("Original");   axes[0].axis("off")
    axes[1].imshow(gray_rgb);      axes[1].set_title("Grayscale");  axes[1].axis("off")
    axes[2].imshow(predicted_rgb); axes[2].set_title("Colorizado"); axes[2].axis("off")

    plt.tight_layout()
    out_path = output_dir / f"{pokemon_id}_comparacao.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    return out_path


def save_predicted_image(pokemon_id: int, predicted_bgr: np.ndarray, output_dir: Path):
    """Salva apenas a imagem colorida predita (sem grade de comparação)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{pokemon_id}.png"
    cv2.imwrite(str(out_path), predicted_bgr)
    return out_path


# =============================================================================
# Curva de loss
# =============================================================================

def plot_loss_curve(train_losses: list, output_dir: Path, filename: str = "loss_curve.png"):
    """
    Gera e salva o gráfico da curva de loss ao longo das épocas.

    Parâmetros
    ----------
    train_losses : list de float — loss média por época
    output_dir   : Path
    filename     : str
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, train_losses, marker="o", markersize=3, linewidth=1.5, label="Train Loss (MSE)")
    plt.xlabel("Época")
    plt.ylabel("MSE Loss")
    plt.title("Curva de Loss — Colorização de Pokémons")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = output_dir / filename
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"  Curva de loss salva em: {out_path}")
    return out_path


# =============================================================================
# Cálculo de métricas
# =============================================================================

def compute_mse(predicted_bgr: np.ndarray, original_bgr: np.ndarray) -> float:
    """MSE entre os pixels das imagens coloridas (escala 0–255)."""
    pred = predicted_bgr.astype(np.float32)
    orig = original_bgr.astype(np.float32)
    return float(np.mean((pred - orig) ** 2))


def compute_psnr(predicted_bgr: np.ndarray, original_bgr: np.ndarray) -> float:
    """PSNR (dB) entre imagem predita e original."""
    mse = compute_mse(predicted_bgr, original_bgr)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(255.0 ** 2 / mse))

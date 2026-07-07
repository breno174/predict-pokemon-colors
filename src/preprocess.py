"""
preprocess.py
=============
Converte os sprites dos Pokémons (RGBA, 96x96) para o espaço de cores LAB
e salva os canais L e AB separadamente como arrays NumPy (.npy).

Uso:
    python src/preprocess.py

Saída:
    data/train/L/{id}.npy    — canal L dos pokémons de treino (#152–#1015)
    data/train/AB/{id}.npy   — canais AB dos pokémons de treino
    data/test/L/{id}.npy     — canal L dos pokémons de teste (#1–#151)
    data/test/AB/{id}.npy    — canais AB dos pokémons de teste
"""

import os
import cv2
import numpy as np
from pathlib import Path

from color_groups import generate_color_group_manifest

# =============================================================================
# Configuração
# =============================================================================

# Caminho raiz do projeto (pasta onde este script está sendo executado)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPRITES_DIR = PROJECT_ROOT / "sprites" / "sprites" / "pokemon"
DATA_DIR    = PROJECT_ROOT / "data"

TRAIN_IDS = range(152, 1016)   # 152 até 1015 (inclusive)
TEST_IDS  = range(1, 152)      # 1 até 151 (inclusive)

# =============================================================================
# Funções auxiliares
# =============================================================================

def load_sprite_as_rgb(sprite_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Carrega um sprite PNG (RGBA, fundo transparente) e o compõe sobre
    fundo branco, retornando uma imagem BGR uint8 pronta para conversão.

    Retorna None se o arquivo não existir ou não puder ser lido.
    """
    if not sprite_path.exists():
        return None

    # Lê com canal alpha (IMREAD_UNCHANGED)
    image = cv2.imread(str(sprite_path), cv2.IMREAD_UNCHANGED)

    if image is None:
        return None

    # Se já for BGR (sem canal alpha), retorna diretamente
    if image.ndim == 2:
        # Imagem em escala de cinza — converte para BGR
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        mask = np.ones(image.shape[:2], dtype=bool)
        return image, mask

    if image.shape[2] == 3:
        # Já é BGR, sem transparência
        mask = np.ones(image.shape[:2], dtype=bool)
        return image, mask

    if image.shape[2] == 4:
        # BGRA — compõe sobre fundo branco
        bgr   = image[:, :, :3].astype(np.float32)
        alpha = image[:, :,  3].astype(np.float32) / 255.0
        mask = alpha > 0.0

        white = np.ones_like(bgr) * 255.0
        composed = alpha[..., np.newaxis] * bgr + (1.0 - alpha[..., np.newaxis]) * white
        image = composed.astype(np.uint8)
    else:
        mask = np.ones(image.shape[:2], dtype=bool)

    # Garante tamanho exato de 96x96 para evitar erros no DataLoader (torch.stack)
    if image.shape[:2] != (96, 96):
        image = cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST).astype(bool)

    return image, mask


def bgr_to_lab_channels(bgr_image: np.ndarray):
    """
    Converte uma imagem BGR uint8 para o espaço LAB e retorna:
      - L  : array float32, normalizado em [-1, 1]
      - AB : array float32 com shape (2, H, W), normalizado em [-1, 1]

    No OpenCV, após COLOR_BGR2LAB em uint8:
      L  ∈ [0, 255]  (originalmente 0–100, escalonado)
      A  ∈ [0, 255]  (128 = neutro)
      B  ∈ [0, 255]  (128 = neutro)

    Normalização adotada:
      L  → (valor / 127.5) - 1.0   ⟹  [-1, 1]
      AB → (valor / 128.0) - 1.0   ⟹  [-1, 1]
    """
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    L_ch, A_ch, B_ch = cv2.split(lab)

    L_norm  = (L_ch.astype(np.float32) / 127.5) - 1.0          # shape (H, W)
    A_norm  = (A_ch.astype(np.float32) / 128.0) - 1.0           # shape (H, W)
    B_norm  = (B_ch.astype(np.float32) / 128.0) - 1.0           # shape (H, W)

    AB_norm = np.stack([A_norm, B_norm], axis=0)                 # shape (2, H, W)

    return L_norm, AB_norm


def save_channels(pokemon_id: int, L: np.ndarray, AB: np.ndarray, mask: np.ndarray, split: str):
    """
    Salva os canais L e AB em:
        data/{split}/L/{id}.npy
        data/{split}/AB/{id}.npy
    """
    l_dir  = DATA_DIR / split / "L"
    ab_dir = DATA_DIR / split / "AB"
    mask_dir = DATA_DIR / split / "mask"
    l_dir.mkdir(parents=True, exist_ok=True)
    ab_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    np.save(l_dir  / f"{pokemon_id}.npy", L)
    np.save(ab_dir / f"{pokemon_id}.npy", AB)
    np.save(mask_dir / f"{pokemon_id}.npy", mask.astype(np.bool_))


# =============================================================================
# Pipeline principal
# =============================================================================

def process_split(ids: range, split: str):
    """Processa todos os Pokémons de um determinado split (train/test)."""
    success = 0
    missing = []
    processed_ids = []

    for pokemon_id in ids:
        sprite_path = SPRITES_DIR / f"{pokemon_id}.png"
        loaded = load_sprite_as_rgb(sprite_path)

        if loaded is None:
            missing.append(pokemon_id)
            print(f"  [AVISO] Sprite não encontrado: {sprite_path.name}")
            continue

        bgr, mask = loaded
        L, AB = bgr_to_lab_channels(bgr)
        save_channels(pokemon_id, L, AB, mask, split)
        success += 1
        processed_ids.append(pokemon_id)

    print(f"\n[{split.upper()}] Processados: {success} | Ausentes: {len(missing)}")
    if missing:
        print(f"  IDs ausentes: {missing}")

    manifest_path = generate_color_group_manifest(DATA_DIR / split, processed_ids)
    print(f"  Manifesto de grupos salvo em: {manifest_path}")

    return success, missing


def main():
    print("=" * 60)
    print("  Pre-processamento - Colorizacao de Pokemons")
    print("=" * 60)
    print(f"  Sprites em:  {SPRITES_DIR}")
    print(f"  Dados em:    {DATA_DIR}")
    print()

    print("[1/2] Processando conjunto de TREINO (#152 a #1015)...")
    process_split(TRAIN_IDS, "train")

    print("\n[2/2] Processando conjunto de TESTE (#1 a #151)...")
    process_split(TEST_IDS, "test")

    print("\nOK! Pre-processamento concluido!")
    print(f"   Dados salvos em: {DATA_DIR}")


if __name__ == "__main__":
    main()

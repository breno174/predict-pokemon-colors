"""
train.py  —  Versão CPU (desenvolvimento local)
================================================
Treina a ColorizationNet nos pokémons #152–#1015.

Uso:
    python src/train.py [--epochs N] [--batch_size N] [--lr LR] [--base_ch N]

Saídas:
    outputs/checkpoints/best_model.pth          — melhor modelo (menor loss)
    outputs/checkpoints/checkpoint_epoch_N.pth  — checkpoint a cada 5 épocas
    outputs/plots/loss_curve.png                — curva de loss
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Importações locais
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import PokemonDataset
from model   import ColorizationNet
from utils   import plot_loss_curve

# =============================================================================
# Configuração padrão (CPU local)
# =============================================================================

DEFAULT_EPOCHS     = 30       # Poucas épocas para validar funcionamento local
DEFAULT_BATCH_SIZE = 8        # Pequeno para caber na RAM sem GPU
DEFAULT_LR         = 1e-3
DEFAULT_BASE_CH    = 32       # Arquitetura leve
CHECKPOINT_EVERY   = 5        # Salvar checkpoint a cada N épocas


# =============================================================================
# Função de treinamento
# =============================================================================

def train(args):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_DIR     = PROJECT_ROOT / "data"
    OUTPUT_DIR   = PROJECT_ROOT / "outputs"
    CKPT_DIR     = OUTPUT_DIR / "checkpoints"
    PLOT_DIR     = OUTPUT_DIR / "plots"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Dispositivo ──────────────────────────────────────────────────────────
    device = torch.device("cpu")
    print(f"  Dispositivo: {device}")

    # ── Dataset e DataLoader ─────────────────────────────────────────────────
    print("  Carregando dataset de treino...")
    train_dataset = PokemonDataset(DATA_DIR / "train", augment=True)
    train_loader  = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,   # 0 para compatibilidade com Windows (sem multiprocessing)
        pin_memory=False,
    )
    print(f"  Amostras de treino: {len(train_dataset)}")
    print(f"  Batches por época:  {len(train_loader)}")

    # ── Modelo ───────────────────────────────────────────────────────────────
    model     = ColorizationNet(base_ch=args.base_ch).to(device)
    total_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parâmetros treináveis: {total_par:,}")

    # ── Loss e Optimizer ─────────────────────────────────────────────────────
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ── Loop de treino ───────────────────────────────────────────────────────
    train_losses = []
    best_loss    = float("inf")

    print(f"\n{'='*55}")
    print(f"  Iniciando treino: {args.epochs} épocas, batch={args.batch_size}, lr={args.lr}")
    print(f"{'='*55}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch in train_loader:
            L  = batch["L"].to(device)   # (B, 1, H, W)
            AB = batch["AB"].to(device)  # (B, 2, H, W)

            optimizer.zero_grad()
            pred_AB = model(L)
            loss    = criterion(pred_AB, AB)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        elapsed  = time.time() - t0

        print(f"  Época [{epoch:3d}/{args.epochs}]  loss: {avg_loss:.6f}  ({elapsed:.1f}s)")

        # Salva melhor modelo
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "loss": best_loss, "args": vars(args)},
                CKPT_DIR / "best_model.pth"
            )

        # Checkpoint periódico
        if epoch % CHECKPOINT_EVERY == 0:
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "optimizer_state": optimizer.state_dict(),
                 "loss": avg_loss, "args": vars(args)},
                CKPT_DIR / f"checkpoint_epoch_{epoch:03d}.pth"
            )
            print(f"    Checkpoint salvo (epoca {epoch})")

    # ── Pós-treino ───────────────────────────────────────────────────────────
    print(f"\nTreino concluido! Melhor loss: {best_loss:.6f}")
    print(f"   Modelo salvo em: {CKPT_DIR / 'best_model.pth'}")

    plot_loss_curve(train_losses, PLOT_DIR)

    return model, train_losses


# =============================================================================
# Ponto de entrada
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Treino CPU — Colorização de Pokémons")
    parser.add_argument("--epochs",     type=int,   default=DEFAULT_EPOCHS,     help="Número de épocas")
    parser.add_argument("--batch_size", type=int,   default=DEFAULT_BATCH_SIZE, help="Tamanho do batch")
    parser.add_argument("--lr",         type=float, default=DEFAULT_LR,         help="Learning rate")
    parser.add_argument("--base_ch",    type=int,   default=DEFAULT_BASE_CH,    help="Filtros base do encoder")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)

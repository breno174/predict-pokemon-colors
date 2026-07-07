"""
train.py -- Versao CPU (desenvolvimento local)
================================================
Treina a ColorizationNetV2 (classificacao) nos pokemons #152-#1015.

Uso:
    python src/train.py [--epochs N] [--batch_size N] [--lr LR] [--base_ch N] [--n_bins N]

Saidas:
    outputs/checkpoints/best_model.pth
    outputs/checkpoints/checkpoint_epoch_N.pth
    outputs/plots/loss_curve.png
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

# Importacoes locais
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset    import PokemonDataset
from model      import ColorizationNetV2
from color_bins import compute_class_weights, N_BINS, IGNORE_INDEX
from color_groups import print_color_group_counts
from utils      import plot_loss_curve

# =============================================================================
# Configuracao padrao (CPU local)
# =============================================================================

DEFAULT_EPOCHS     = 30
DEFAULT_BATCH_SIZE = 8
DEFAULT_LR         = 1e-3
DEFAULT_BASE_CH    = 32
DEFAULT_N_BINS     = N_BINS   # 20
CHECKPOINT_EVERY   = 5


# =============================================================================
# Funcao de treinamento
# =============================================================================

def train(args):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_DIR     = PROJECT_ROOT / "data"
    OUTPUT_DIR   = PROJECT_ROOT / "outputs"
    CKPT_DIR     = OUTPUT_DIR / "checkpoints"
    PLOT_DIR     = OUTPUT_DIR / "plots"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    num_bins = args.n_bins ** 2   # Q = N^2

    # -- Dispositivo --
    device = torch.device("cpu")
    print(f"  Dispositivo: {device}")

    # -- Dataset e DataLoader --
    print("  Carregando dataset de treino...")
    train_dataset = PokemonDataset(DATA_DIR / "train", augment=True, n_bins=args.n_bins)
    color_group_ids = train_dataset.get_color_group_ids()
    print_color_group_counts(color_group_ids)

    sampler = None
    shuffle = True
    if args.balance_color_groups:
        sampler = WeightedRandomSampler(
            weights=train_dataset.get_color_group_sample_weights(),
            num_samples=len(train_dataset),
            replacement=True,
        )
        shuffle = False
        print("  Balanceamento por grupos de cor: ligado")
    else:
        print("  Balanceamento por grupos de cor: desligado")

    train_loader  = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=0,
        pin_memory=False,
    )
    print(f"  Amostras de treino: {len(train_dataset)}")
    print(f"  Batches por epoca:  {len(train_loader)}")
    print(f"  N_BINS={args.n_bins}, Q={num_bins}")

    # -- Modelo --
    model     = ColorizationNetV2(base_ch=args.base_ch, num_bins=num_bins).to(device)
    total_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parametros treinaveis: {total_par:,}")

    # -- Pesos de rebalanceamento --
    class_weights = compute_class_weights(train_dataset, n_bins=args.n_bins).to(device)

    # -- Loss e Optimizer --
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # -- Loop de treino --
    train_losses = []
    best_loss    = float("inf")

    print(f"\n{'='*60}")
    print(f"  Treino V2 (classificacao): {args.epochs} epocas, batch={args.batch_size}")
    print(f"  lr={args.lr}, base_ch={args.base_ch}, n_bins={args.n_bins} (Q={num_bins})")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch in train_loader:
            L       = batch["L"].to(device)         # (B, 1, H, W)
            AB_bins = batch["AB_bins"].to(device)    # (B, H, W) LongTensor

            optimizer.zero_grad()
            logits = model(L)                        # (B, Q, H, W)
            loss   = criterion(logits, AB_bins)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        elapsed  = time.time() - t0

        print(f"  Epoca [{epoch:3d}/{args.epochs}]  loss: {avg_loss:.6f}  ({elapsed:.1f}s)")

        # Salva melhor modelo
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "loss": best_loss, "model_version": "v2",
                 "args": {"base_ch": args.base_ch, "n_bins": args.n_bins,
                          "num_bins": num_bins, "epochs": args.epochs,
                          "batch_size": args.batch_size, "lr": args.lr,
                          "balance_color_groups": args.balance_color_groups}},
                CKPT_DIR / "best_model.pth"
            )

        # Checkpoint periodico
        if epoch % CHECKPOINT_EVERY == 0:
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "optimizer_state": optimizer.state_dict(),
                 "loss": avg_loss, "model_version": "v2",
                 "args": {"base_ch": args.base_ch, "n_bins": args.n_bins,
                          "num_bins": num_bins, "epochs": args.epochs,
                          "batch_size": args.batch_size, "lr": args.lr,
                          "balance_color_groups": args.balance_color_groups}},
                CKPT_DIR / f"checkpoint_epoch_{epoch:03d}.pth"
            )
            print(f"    Checkpoint salvo (epoca {epoch})")

    # -- Pos-treino --
    print(f"\nTreino concluido! Melhor loss: {best_loss:.6f}")
    print(f"   Modelo salvo em: {CKPT_DIR / 'best_model.pth'}")

    plot_loss_curve(train_losses, PLOT_DIR)

    return model, train_losses


# =============================================================================
# Ponto de entrada
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Treino V2 (classificacao) - Colorizacao de Pokemons")
    parser.add_argument("--epochs",     type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int,   default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr",         type=float, default=DEFAULT_LR)
    parser.add_argument("--base_ch",    type=int,   default=DEFAULT_BASE_CH)
    parser.add_argument("--n_bins",     type=int,   default=DEFAULT_N_BINS,
                        help="Divisoes por eixo AB (Q = n_bins^2)")
    parser.add_argument("--balance_color_groups", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Usa WeightedRandomSampler para balancear grupos de cor")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)

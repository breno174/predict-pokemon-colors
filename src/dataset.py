"""
dataset.py
==========
Define o PokemonDataset — um torch.utils.data.Dataset que carrega os canais
L e AB pré-processados dos Pokémons.

Cada amostra retornada é um dicionário:
    {
        "L"  : FloatTensor de shape (1, H, W)  — entrada da rede
        "AB" : FloatTensor de shape (2, H, W)  — alvo da rede
        "id" : int                              — número do Pokémon
    }
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class PokemonDataset(Dataset):
    """
    Dataset de canais LAB de Pokémons pré-processados.

    Parâmetros
    ----------
    data_dir : str ou Path
        Diretório base (ex: 'data/train' ou 'data/test').
    augment : bool
        Se True, aplica flip horizontal aleatório (apenas no treino).
    """

    def __init__(self, data_dir: str | Path, augment: bool = False):
        self.data_dir = Path(data_dir)
        self.augment  = augment

        self.l_dir  = self.data_dir / "L"
        self.ab_dir = self.data_dir / "AB"

        # Lista os IDs disponíveis (baseado nos arquivos .npy do canal L)
        l_files = sorted(self.l_dir.glob("*.npy"), key=lambda p: int(p.stem))
        self.ids = [int(p.stem) for p in l_files]

        if len(self.ids) == 0:
            raise RuntimeError(
                f"Nenhum arquivo .npy encontrado em '{self.l_dir}'.\n"
                "Execute 'python src/preprocess.py' primeiro."
            )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        pokemon_id = self.ids[index]

        # Carrega canais
        L  = np.load(self.l_dir  / f"{pokemon_id}.npy")   # (H, W)    float32
        AB = np.load(self.ab_dir / f"{pokemon_id}.npy")   # (2, H, W) float32

        # Augmentação: flip horizontal aleatório (apenas no treino)
        if self.augment and torch.rand(1).item() > 0.5:
            L  = np.fliplr(L).copy()
            AB = np.flip(AB, axis=2).copy()

        # Adiciona dimensão do canal: L → (1, H, W)
        L_tensor  = torch.from_numpy(L).unsqueeze(0)    # (1, H, W)
        AB_tensor = torch.from_numpy(AB)                # (2, H, W)

        return {
            "L"  : L_tensor,
            "AB" : AB_tensor,
            "id" : pokemon_id,
        }


# =============================================================================
# Teste rápido (executar este arquivo diretamente)
# =============================================================================
if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    print("--- Verificando dataset de TREINO ---")
    train_ds = PokemonDataset(PROJECT_ROOT / "data" / "train", augment=True)
    print(f"  Total de amostras: {len(train_ds)}")

    sample = train_ds[0]
    print(f"  ID:     {sample['id']}")
    print(f"  L  shape: {sample['L'].shape},  dtype: {sample['L'].dtype}")
    print(f"  AB shape: {sample['AB'].shape}, dtype: {sample['AB'].dtype}")
    print(f"  L  range: [{sample['L'].min():.3f}, {sample['L'].max():.3f}]")
    print(f"  AB range: [{sample['AB'].min():.3f}, {sample['AB'].max():.3f}]")

    loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    batch = next(iter(loader))
    print(f"\n  Batch L  shape: {batch['L'].shape}")
    print(f"  Batch AB shape: {batch['AB'].shape}")

    print("\n--- Verificando dataset de TESTE ---")
    test_ds = PokemonDataset(PROJECT_ROOT / "data" / "test", augment=False)
    print(f"  Total de amostras: {len(test_ds)}")
    print("\nOK! Dataset funcionando corretamente!")

"""
color_bins.py
=============
Quantizacao do espaco de cores AB em bins discretos para abordagem
de classificacao na colorizacao (baseado em Zhang et al., 2016).

O espaco AB normalizado [-1, 1] eh dividido em uma grade N x N,
resultando em Q = N*N bins totais. Cada bin tem um valor central
(a_center, b_center) que representa a cor daquele bin.
"""

import numpy as np
import torch
from pathlib import Path


# =============================================================================
# Configuracao padrao
# =============================================================================

N_BINS = 20       # Divisoes por eixo (A e B)
Q = N_BINS ** 2   # Total de bins: 400
IGNORE_INDEX = -100

# Range normalizado dos canais AB
AB_MIN = -1.0
AB_MAX =  1.0


# =============================================================================
# Centros dos bins
# =============================================================================

def _build_bin_centers(n_bins: int = N_BINS):
    """
    Constroi a grade de centros dos bins.

    Retorna
    -------
    centers : np.ndarray, shape (Q, 2)
        Cada linha eh (a_center, b_center) do bin correspondente.
    """
    # Centros igualmente espacados em cada eixo
    edges = np.linspace(AB_MIN, AB_MAX, n_bins + 1)
    centers_1d = (edges[:-1] + edges[1:]) / 2.0   # ponto medio de cada intervalo

    # Grade 2D: todas as combinacoes (a, b)
    a_grid, b_grid = np.meshgrid(centers_1d, centers_1d, indexing="ij")
    centers = np.stack([a_grid.ravel(), b_grid.ravel()], axis=1)  # (Q, 2)

    return centers.astype(np.float32)


# Cache global dos centros
BIN_CENTERS = _build_bin_centers(N_BINS)   # shape (Q, 2)

# Largura de cada bin
BIN_WIDTH = (AB_MAX - AB_MIN) / N_BINS


# =============================================================================
# Conversao: AB continuo -> indice de bin
# =============================================================================

def ab_to_bin_index(AB_norm: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """
    Converte valores AB normalizados em indices de bin.

    Parametros
    ----------
    AB_norm : np.ndarray, shape (2, H, W), dtype float32
        Canais A e B normalizados em [-1, 1].
    n_bins : int
        Numero de divisoes por eixo.

    Retorna
    -------
    bin_indices : np.ndarray, shape (H, W), dtype int64
        Indice do bin para cada pixel, em [0, Q-1].
    """
    A = AB_norm[0]   # (H, W)
    B = AB_norm[1]   # (H, W)

    # Mapeia de [-1, 1] para [0, n_bins-1]
    a_idx = np.clip(((A - AB_MIN) / (AB_MAX - AB_MIN) * n_bins).astype(int), 0, n_bins - 1)
    b_idx = np.clip(((B - AB_MIN) / (AB_MAX - AB_MIN) * n_bins).astype(int), 0, n_bins - 1)

    # Indice linear: i = a_idx * n_bins + b_idx
    bin_indices = a_idx * n_bins + b_idx

    return bin_indices.astype(np.int64)


# =============================================================================
# Conversao: indice de bin -> AB continuo
# =============================================================================

def bin_index_to_ab(bin_indices: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """
    Converte indices de bin de volta para valores AB continuos (centro do bin).

    Parametros
    ----------
    bin_indices : np.ndarray, shape (H, W) ou (B, H, W), dtype int64
    n_bins : int

    Retorna
    -------
    AB : np.ndarray, shape (2, H, W) ou (2, B, H, W), dtype float32
    """
    centers = _build_bin_centers(n_bins)
    ab = centers[bin_indices]
    if bin_indices.ndim == 2:
        return np.moveaxis(ab, -1, 0)
    return np.moveaxis(ab, -1, 1)


# =============================================================================
# Conversao: probabilidades sobre bins -> AB continuo (com temperatura)
# =============================================================================

def bin_probs_to_ab_numpy(probs: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """
    Converte probabilidades sobre bins para valores AB continuos
    via media ponderada.

    Parametros
    ----------
    probs : np.ndarray, shape (Q, H, W)
        Probabilidade de cada bin para cada pixel.

    Retorna
    -------
    AB : np.ndarray, shape (2, H, W)
    """
    centers = _build_bin_centers(n_bins)   # (Q, 2)
    Q_val = centers.shape[0]

    # (Q, 2) x (Q, H, W) -> soma ponderada
    # centers[:, 0] eh A, centers[:, 1] eh B
    A_pred = np.sum(probs * centers[:, 0].reshape(Q_val, 1, 1), axis=0)  # (H, W)
    B_pred = np.sum(probs * centers[:, 1].reshape(Q_val, 1, 1), axis=0)  # (H, W)

    return np.stack([A_pred, B_pred], axis=0).astype(np.float32)  # (2, H, W)


def bin_logits_to_ab_torch(logits: torch.Tensor, temperature: float = 0.38,
                           n_bins: int = N_BINS) -> torch.Tensor:
    """
    Converte logits sobre bins para valores AB continuos usando softmax
    com temperatura (annealed mean).

    Parametros
    ----------
    logits : torch.Tensor, shape (B, Q, H, W)
        Logits crus da rede.
    temperature : float
        Temperatura para o softmax. Menor = cores mais vibrantes.
    n_bins : int

    Retorna
    -------
    AB : torch.Tensor, shape (B, 2, H, W)
    """
    centers = _build_bin_centers(n_bins)   # (Q, 2) numpy
    centers_t = torch.from_numpy(centers).to(logits.device)  # (Q, 2)

    # Softmax com temperatura
    probs = torch.softmax(logits / temperature, dim=1)   # (B, Q, H, W)

    # Media ponderada: para cada pixel, AB = sum(prob_i * center_i)
    # centers_t[:, 0] -> (Q,) -> (1, Q, 1, 1)
    A_centers = centers_t[:, 0].reshape(1, -1, 1, 1)  # (1, Q, 1, 1)
    B_centers = centers_t[:, 1].reshape(1, -1, 1, 1)  # (1, Q, 1, 1)

    A_pred = (probs * A_centers).sum(dim=1, keepdim=True)  # (B, 1, H, W)
    B_pred = (probs * B_centers).sum(dim=1, keepdim=True)  # (B, 1, H, W)

    return torch.cat([A_pred, B_pred], dim=1)   # (B, 2, H, W)


# =============================================================================
# Rebalanceamento de classes
# =============================================================================

def compute_class_weights(dataset, n_bins: int = N_BINS,
                          lambda_smooth: float = 0.5) -> torch.Tensor:
    """
    Calcula pesos por classe (bin) baseado na frequencia no dataset.
    Classes raras recebem peso maior.

    Parametros
    ----------
    dataset : PokemonDataset
        Dataset de treino com campo "AB".
    n_bins : int
    lambda_smooth : float
        Fator de suavizacao (0 = sem suavizacao, 1 = pesos uniformes).

    Retorna
    -------
    weights : torch.Tensor, shape (Q,)
    """
    Q_val = n_bins ** 2
    counts = np.zeros(Q_val, dtype=np.float64)

    print("  Calculando pesos de rebalanceamento de classes...")
    for i in range(len(dataset)):
        sample = dataset[i]
        if "AB_bins" in sample:
            bins = sample["AB_bins"].numpy()
            bins = bins[bins != IGNORE_INDEX]
        else:
            AB = sample["AB"].numpy()   # (2, H, W)
            bins = ab_to_bin_index(AB, n_bins).ravel()

        if bins.size == 0:
            continue

        unique, cnts = np.unique(bins, return_counts=True)
        for u, c in zip(unique, cnts):
            counts[u] += c

    # Frequencia normalizada
    total = counts.sum()
    if total == 0:
        return torch.ones(Q_val)

    freq = counts / total   # (Q,)

    # Peso inverso suavizado
    weights = 1.0 / ((1.0 - lambda_smooth) * freq + lambda_smooth / Q_val + 1e-10)

    # Normaliza para que a media dos pesos seja 1
    weights = weights / weights.mean()

    return torch.from_numpy(weights).float()


# =============================================================================
# Teste rapido
# =============================================================================

if __name__ == "__main__":
    print(f"N_BINS = {N_BINS}")
    print(f"Q (total de bins) = {Q}")
    print(f"BIN_WIDTH = {BIN_WIDTH:.4f}")
    print(f"BIN_CENTERS shape = {BIN_CENTERS.shape}")
    print(f"BIN_CENTERS range A: [{BIN_CENTERS[:, 0].min():.3f}, {BIN_CENTERS[:, 0].max():.3f}]")
    print(f"BIN_CENTERS range B: [{BIN_CENTERS[:, 1].min():.3f}, {BIN_CENTERS[:, 1].max():.3f}]")

    # Teste ida e volta: AB -> bin -> AB
    print("\n--- Teste de ida e volta ---")
    test_AB = np.random.uniform(-1, 1, size=(2, 96, 96)).astype(np.float32)
    bins = ab_to_bin_index(test_AB, N_BINS)
    recovered = bin_index_to_ab(bins, N_BINS)

    # O erro maximo deve ser <= BIN_WIDTH / 2
    max_err = np.abs(test_AB - recovered).max()
    print(f"  Erro maximo (ida e volta): {max_err:.4f}")
    print(f"  BIN_WIDTH / 2 = {BIN_WIDTH / 2:.4f}")
    print(f"  Erro <= BIN_WIDTH/2: {max_err <= BIN_WIDTH / 2 + 0.01}")

    # Teste logits -> AB com torch
    print("\n--- Teste logits -> AB (torch) ---")
    dummy_logits = torch.randn(2, Q, 96, 96)
    ab_result = bin_logits_to_ab_torch(dummy_logits, temperature=0.38)
    print(f"  Logits shape: {dummy_logits.shape}")
    print(f"  AB result shape: {ab_result.shape}")
    print(f"  AB range: [{ab_result.min():.3f}, {ab_result.max():.3f}]")

    print("\nOK! color_bins funcionando corretamente!")

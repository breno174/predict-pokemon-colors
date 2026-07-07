# Melhoria da Colorizacao - Abordagem por Classificacao

## Problema

A rede atual usa **MSE Loss** para prever valores continuos de A e B. Isso causa **regressao a media**: para cada pixel, a rede aprende a prever a cor "media" que minimiza o erro quadratico, resultando em uma tonalidade unica e apagada para toda a imagem.

```
Problema com MSE:
  Pixel pode ser vermelho (A=+80) ou azul (A=-80)
  MSE otimo -> A=0 (cinza/neutro)   <-- rede aprende isso
  Resultado: imagem inteira com uma unica tonalidade
```

## Solucao Proposta: Classificacao no Espaco AB Quantizado

Baseada no paper **"Colorful Image Colorization" (Zhang et al., 2016)**:

1. **Quantizar** o espaco AB em uma grade fixa de "bins" (caixas de cor)
2. **Modelo preve distribuicao de probabilidade** sobre os bins para cada pixel
3. **Loss: Cross-Entropy** com rebalanceamento de classes raras
4. **Inferencia**: converte probabilidades de volta para valores AB continuos

```
Antes (MSE - regressao):
  Entrada: L -> [CNN] -> Saida: 2 valores (A, B) continuos
  Loss: MSE(pred, real)
  Resultado: cor media/unica

Depois (Classificacao):
  Entrada: L -> [CNN] -> Saida: Q probabilidades (1 por bin de cor)
  Loss: CrossEntropy(pred_bins, real_bins) + pesos por classe
  Resultado: cores diversas e vibrantes
```

### Como funciona a quantizacao

O espaco AB no OpenCV vai de 0 a 255 (neutro = 128). Apos normalizacao [-1, 1]:
- Dividimos o eixo A em N partes e o eixo B em N partes
- Isso cria uma grade N x N = Q bins totais
- Cada pixel eh mapeado para o bin mais proximo
- A rede preve a probabilidade de cada bin

Exemplo com N=20:
```
        B (eixo azul-amarelo)
        ^
   1.0  |  bin(0,19)  bin(1,19)  ...  bin(19,19)
        |  bin(0,18)  bin(1,18)  ...  bin(19,18)
        |  ...
  -1.0  |  bin(0,0)   bin(1,0)   ...  bin(19,0)
        +---------------------------------------> A (eixo verde-vermelho)
       -1.0                                    1.0

Total de bins: 20 x 20 = 400
Cada bin tem um valor central (a_center, b_center)
```

---

## Arquivos a Modificar/Criar

### [NEW] `src/color_bins.py`

Modulo central da quantizacao. Responsabilidades:
- Definir a grade de bins AB (N x N)
- Converter valores AB continuos -> indice de bin
- Converter indice de bin -> valores AB continuos
- Calcular pesos de rebalanceamento por classe (cores raras pesam mais)

Parametros:
- `N_BINS = 20` (grade 20x20 = 400 bins totais)
- Range AB normalizado: [-1.0, 1.0]

---

### [MODIFY] [dataset.py](file:///c:/Users/breno/desenvolvimento/mestrado/color-pokeapi/src/dataset.py)

Mudancas:
- Alem de retornar `AB` (float, para reconstrucao), retornar tambem `AB_bins` (long tensor com o indice do bin de cada pixel)
- `AB_bins` shape: `(H, W)` com valores inteiros em `[0, Q-1]`

```python
# Novo campo no dicionario de retorno:
{
    "L"       : FloatTensor (1, H, W),     # entrada da rede (igual)
    "AB"      : FloatTensor (2, H, W),     # canais AB continuos (para reconstrucao)
    "AB_bins" : LongTensor  (H, W),        # indice do bin para cada pixel (alvo da classificacao)
    "id"      : int,
}
```

---

### [MODIFY] [model.py](file:///c:/Users/breno/desenvolvimento/mestrado/color-pokeapi/src/model.py)

Mudancas:
- Novo modelo `ColorizationNetV2` (mantendo `ColorizationNet` original para compatibilidade)
- Mesma U-Net Encoder-Decoder, porem:
  - Camada de saida: `Conv2d(base_ch, Q, kernel_size=1)` em vez de `Conv2d(base_ch, 2)`
  - **Sem Tanh** na saida (logits crus para CrossEntropy)
  - Saida shape: `(B, Q, H, W)` - logits sobre bins

```python
class ColorizationNetV2(nn.Module):
    # Encoder e Decoder identicos ao ColorizationNet
    # Diferenca: saida
    
    def __init__(self, base_ch=32, num_bins=400):
        ...
        self.output_conv = nn.Conv2d(base_ch, num_bins, kernel_size=1)  # sem Tanh
    
    def forward(self, L):
        ...
        return self.output_conv(d1)  # (B, Q, H, W) - logits
```

---

### [MODIFY] [train.py](file:///c:/Users/breno/desenvolvimento/mestrado/color-pokeapi/src/train.py)

Mudancas:
- Usar `ColorizationNetV2` em vez de `ColorizationNet`
- Loss: `CrossEntropyLoss(weight=class_weights)` em vez de `MSELoss`
- O alvo agora eh `AB_bins (B, H, W)` em vez de `AB (B, 2, H, W)`
- Calcular `class_weights` no inicio do treino a partir da distribuicao dos bins no dataset de treino (cores raras ganham peso maior)

```python
# Antes:
pred_AB = model(L)                   # (B, 2, H, W)
loss = mse_loss(pred_AB, AB)

# Depois:
logits = model(L)                    # (B, Q, H, W)
loss = cross_entropy(logits, AB_bins) # AB_bins: (B, H, W) LongTensor
```

**Argumento novo:** `--n_bins` (default=20)

---

### [MODIFY] [evaluate.py](file:///c:/Users/breno/desenvolvimento/mestrado/color-pokeapi/src/evaluate.py)

Mudancas:
- Carregar `ColorizationNetV2`
- Na inferencia, converter logits para AB continuo:
  1. `logits (B, Q, H, W)` -> softmax -> probabilidades
  2. **Annealed mean**: aplicar temperatura T antes do softmax para controlar vivacidade
     - T < 1.0: cores mais vibrantes/contrastadas
     - T = 1.0: distribuicao original
     - T > 1.0: cores mais suaves
  3. Somar ponderado: `AB_pred = sum(prob_i * center_i)` para cada pixel

```python
# Inferencia com temperatura
probs = softmax(logits / T, dim=1)       # (B, Q, H, W)
AB_pred = bin_probs_to_ab(probs, centers) # (B, 2, H, W)
```

**Argumento novo:** `--temperature` (default=0.38, valor do paper original)

---

### [MODIFY] [utils.py](file:///c:/Users/breno/desenvolvimento/mestrado/color-pokeapi/src/utils.py)

Mudancas menores:
- Nova funcao `bin_probs_to_ab(probs, centers, temperature)` para converter probabilidades de bins para valores AB
- Manter funcoes existentes para compatibilidade

---

## Detalhes Tecnicos

### Rebalanceamento de Classes

Cores raras (ex: roxo, rosa) sao muito menos frequentes que cores comuns (ex: tons de bege/marrom do fundo branco). Sem rebalanceamento, a rede ignora cores raras.

```
Calculo dos pesos:
1. Contar frequencia de cada bin no dataset de treino
2. Normalizar frequencias: p_i = freq_i / sum(freq)
3. Aplicar suavizacao: w_i = 1 / ((1 - lambda) * p_i + lambda / Q)
4. Normalizar pesos: w_i = w_i / sum(w_i) * Q
   onde lambda = 0.5 (fator de suavizacao), Q = total de bins
```

### Temperatura na Inferencia

O parametro de temperatura T controla a "confianca" das cores:

| T | Efeito |
|---|---|
| 0.2 | Cores muito vibrantes, possivelmente artefatos |
| 0.38 | Recomendado (paper Zhang et al.) |
| 1.0 | Cores suaves, mais proximo da distribuicao real |

---

## Compatibilidade

- O modelo `ColorizationNet` (v1, MSE) continuara existindo em `model.py`
- O novo `ColorizationNetV2` sera adicionado ao mesmo arquivo
- O `evaluate.py` detectara automaticamente a versao pelo checkpoint (campo `"model_version"`)

---

## Verificacao

### Testes automatizados
1. `python src/color_bins.py` - teste da quantizacao (ida e volta)
2. `python src/model.py` - forward pass do novo modelo
3. `python src/train.py --epochs 3 --n_bins 20` - treino rapido para validar
4. `python src/evaluate.py --temperature 0.38` - gerar predicoes

### Verificacao visual
- Comparar predicoes V1 (MSE, cor unica) vs V2 (classificacao, cores diversas)
- Os pokemons de teste devem apresentar cores variadas e mais proximas do original

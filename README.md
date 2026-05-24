# Colorização de Pokémons com CNN (PyTorch)

Projeto de mestrado: treinamento de uma CNN Encoder-Decoder para **colorização automática** de sprites de Pokémon usando o espaço de cores **CIELAB**.

## Como funciona

```
Imagem colorida original
        ↓
Converter para LAB
        ↓
Entrada: canal L (luminosidade)  →  [CNN Encoder-Decoder]  →  Saída: canais A, B (cor)
        ↓
Reconstruir imagem colorida (L + AB predito)
```

**Split:**
| Conjunto | Pokémons | Descrição |
|---|---|---|
| Treino | #152 – #1015 | Aprendizado da rede |
| Teste  | #1 – #151   | Avaliação (Kanto) |

---

## Estrutura do Projeto

```
color-pokeapi/
├── sprites/               # Repositório de sprites (PokeAPI)
├── data/                  # Canais L e AB pré-processados (.npy)
│   ├── train/L/ e train/AB/
│   └── test/L/  e test/AB/
├── src/                   # Código CPU (desenvolvimento local)
│   ├── preprocess.py      # Conversão RGBA → LAB
│   ├── dataset.py         # PokemonDataset (torch.utils.data.Dataset)
│   ├── model.py           # CNN Encoder-Decoder (U-Net simplificada)
│   ├── train.py           # Loop de treino CPU
│   ├── evaluate.py        # Avaliação e geração de imagens
│   └── utils.py           # Funções auxiliares
├── colab/                 # Versão GPU para Google Colab
│   ├── train_colab.py
│   ├── evaluate_colab.py
│   └── pokemon_colorization.ipynb  ← notebook principal
├── outputs/               # Gerado automaticamente
│   ├── checkpoints/       # Pesos da rede (.pth)
│   ├── predictions/       # Imagens coloridas + grades de comparação
│   └── plots/             # Curva de loss, métricas
└── requirements.txt
```

---

## Instalação (local — CPU)

```bash
pip install -r requirements.txt
```

---

## Uso — Versão Local (CPU)

### 1. Pré-processar os sprites
```bash
python src/preprocess.py
```
Converte os sprites RGBA para canais LAB e salva em `data/`.

### 2. Treinar o modelo
```bash
python src/train.py
# Opções:
python src/train.py --epochs 30 --batch_size 8 --lr 0.001 --base_ch 32
```

### 3. Avaliar e gerar imagens coloridas
```bash
python src/evaluate.py
# Opções:
python src/evaluate.py --checkpoint outputs/checkpoints/best_model.pth --base_ch 32
```

---

## Uso — Google Colab (GPU)

1. Faça upload do projeto para o Google Drive
2. Abra `colab/pokemon_colorization.ipynb` no Colab
3. Ative GPU: *Runtime → Change runtime type → T4 GPU*
4. Ajuste o caminho `PROJECT_ROOT` na célula de configuração
5. Execute todas as células em ordem

> O notebook cobre: verificação de GPU, montagem do Drive, pré-processamento, treinamento (150 épocas, batch=32, `base_ch=64`), curva de loss, avaliação com MSE/PSNR e visualização dos resultados.

---

## Arquitetura do Modelo

CNN **Encoder-Decoder** com skip connections (estilo U-Net):

| Componente | Detalhe |
|---|---|
| Entrada | Canal L — shape `(B, 1, 96, 96)` |
| Encoder | 3 blocos Conv+BN+ReLU + MaxPool |
| Bottleneck | 1 bloco Conv+BN+ReLU |
| Decoder | 3 blocos ConvTranspose2d + Conv+BN+ReLU |
| Skip connections | Concatenação entre encoder e decoder |
| Saída | Canais AB — shape `(B, 2, 96, 96)` + Tanh |
| Loss | MSELoss entre AB predito e AB real |
| base_ch CPU | 32 filtros (≈ 400K parâmetros) |
| base_ch GPU | 64 filtros (≈ 1.6M parâmetros) |

---

## Saídas Geradas

Após a avaliação, você encontrará em `outputs/predictions/`:
- `{id}.png` — imagem colorida prevista pela rede
- `{id}_comparacao.png` — grade: Original | Grayscale | Colorizado
- `outputs/plots/loss_curve.png` — curva de loss
- `outputs/plots/metricas.txt` — MSE e PSNR por Pokémon

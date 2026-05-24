## Colorização dos pokemons:

url padrão para dados de pokemons: (dados gerais)

- Todos os arquivos são imagens coloridas, com fundo transparente, quadradas, com dimensões 96×96.
- https://pokeapi.co/api/v2/pokemon/`{pokemon}`

Eu tenho o objeto de `spites` dos pokemons, exemplo abaixo com o pokemon de numero 132 (o ditto):

> https://pokeapi.co/api/v2/pokemon/ditto

```json
[...] # outros atributos
"sprites": {
    "back_default": "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/back/132.png",
    "back_female": null,
    "back_shiny": "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/back/shiny/132.png",
    "back_shiny_female": null,
    "front_default": "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/132.png",
    "front_female": null,
    "front_shiny": "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/shiny/132.png",
    "front_shiny_female": null,
    [...] # outros atributos
},
[...] # outros atributos
```

no trabalho uso a API da seguinte forma para obter a imagem original do pokemon:

origianal:

`https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/132.png`

versão brilhante:

`https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/shiny/132.png`

Em que a url é interpretada da seguinte forma:

- https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/`{numeroPokemon}`.png

vale resaltar que existe também o acesso a parte das costas do pokemon que é com um `/back` antes do número do pokemon.

Exemplo:

> https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/back/134.png

## Arquivo baixado de fotos dos pokemons

Eu tenho também tenho o arquivo com as fotos dos pokemons em `sprites\sprites` que é um arquivo vizinho ao desse .md atual.

O que pode ser feito ao invés de chamadas por ai, poderia pegar os sprits desse arquivo diretamente. Em que o frontdefaul já está na raiz desse arquivo 'sprites'.

## Objetivo

Treinar uma rede neural para treinar usandos os pokemons

### Regras

- treinar com os pokemons 152 até 1015
- testar com os pokemons 1 até 151

Para isso devemos criar um processo em que vamos trablhar com o Lab (o espaço de cores CIELAB). Em que vamos converter as imagens originais para:

No espaço Lab:

- L = Lightness (luminosidade) → parecido com “preto e branco”
- a = eixo verde ↔ vermelho
- b = eixo azul ↔ amarelo

### Biblioteca

Vamos usar o OpenCv para fazer a conversão das imagens para os canais desejados, por que ela já possue conversão RGB para Lab e separação de canais.

**Exemplo completo:**

```python
import cv2

# Carrega imagem
image = cv2.imread("imagem.jpg")

# OpenCV usa BGR internamente
# Converter para LAB
lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

# Separar canais
L, A, B = cv2.split(lab)

# Salvar canais
cv2.imwrite("canal_L.png", L)
cv2.imwrite("canal_A.png", A)
cv2.imwrite("canal_B.png", B)

print("Canais salvos!")
```

Fluxo típico em IA/computer vision

```
Imagem RGB
    ↓
Converter para LAB
    ↓
Usar:
- L para textura/luminosidade
- A para informação verde-vermelho
- B para informação azul-amarelo
    ↓
Salvar versões
```

## Resultado esperado

No fim vamos então usar os dados salvor para o treinamento da nossa rede neural e em seguida aplicar os testes para ver os dados de previsão.

**Colorização de imagens usando redes neurais**

```
Imagem colorida original
        ↓
Converter para LAB
        ↓
Usar:
- L como entrada
- A e B como saída esperada
        ↓
Treinar rede neural
        ↓
Dar uma imagem grayscale/L nova
        ↓
Rede prevê canais A e B
        ↓
Reconstruir imagem colorida
```

Eu gostaria de começar usando CNN Encoder-Decoder com pytorch e adicionar ao final um resultado esperado com LOSS MSE.

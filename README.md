# Seleção de hiperparâmetros da deconvolução Lp por CNN

Estimação supervisionada de (p, λ) da deconvolução sísmica IRLS com norma Lp, usando uma CNN 1D treinada com rótulos de um algoritmo genético (GA).

A ideia é simples: o GA encontra bons (p, λ), mas custa caro (≈ 29 min por traço). A CNN aprende a imitar o GA e estima os parâmetros em ~11 ms por traço, depois do treino offline.


## Instruções de Execução do Código:

Todos os códigos foram executados no google colab, com integração do google drive.
Se for rodar o código, troque o path

Path('/content/drive/MyDrive/Deep_Learning_Parameter_Estimation')

pelo path aonde você deseja salvar e obter os arquivos salvos, em ambos os notebooks.

Dado do Alaska pré-empilhamento (não coube no repositório): https://drive.google.com/file/d/1TiwrXjyN1TZYvigR6iQz7ifgfSdmVy0A/view?usp=sharing


## Problema

Modelo convolucional com ruído α-estável:

```
x = W r + η
```

A refletividade é estimada minimizando

```
J(r) = (1/p) ||x − W r||_p^p + λ ||r||_1
```

resolvido por IRLS (100 iterações), com o sistema linear a cada iteração:

```
(Wᵀ Q^k W + λ R^k) r^{k+1} = Wᵀ Q^k x
Q^k = diag[(|e_n^k|² + ε)^((p−2)/2)],   R^k = diag[(|r_i^k|² + ε)^(−1/2)]
```

O desafio é escolher (p, λ) para cada traço.

## Método

- **Professor (GA):** população 24, até 25 gerações, aptidão = PCC entre r verdadeira e r̂ do IRLS. Limites: p ∈ [1,01; 2], λ ∈ [0,1; 2].
- **Aluno (CNN 1D, 1.750 parâmetros):**

  | Camada | Parâmetros |
  |---|---|
  | Conv1D(8, k=9) + AvgPool | 80 |
  | Conv1D(16, k=5) + AvgPool | 656 |
  | Conv1D(16, k=3) + GlobalAvgPool | 784 |
  | Dense(12) | 204 |
  | Dense(2, sigmoid) | 26 |

  Perda Huber (δ = 0,2), Adam (1e-3), batch 16, até 300 épocas com early stopping (paciência 20). Ensemble de 5 seeds: média = previsão, desvio = incerteza.

- **Normalização:**
  - entrada: z-score global, com média e desvio do treino;
  - saída: p e λ em [0, 1] pelos limites do GA;
  - dado real: amplitude canônica `x_can = x · s_ref / s(x)`, com `s(x) = Q75(|x − mediana(x)|)`.

## Dados

- **Sintético principal:** 960 traços = 4 ρ × 4 GSNR × 3 α × 2 wavelets × 10 realizações.
  - Refletividade Bernoulli-Gauss com ρ ∈ {0,03; 0,05; 0,10; 0,20}.
  - GSNR ∈ {10, 15, 20, 40} dB e α ∈ {1,6; 1,8; 2,0}.
  - Wavelets Ricker e bolha/fantasma.
  - Divisão por realização: 672 / 96 / 192.
- **alpha_stress:** 1.620 rótulos com α de 1,2 a 2,0 (robustez e extrapolação em α).
- **synthetic2:** 20 refletividades externas, α = 1,7, 15 dB.
- **Dado real:** Alaska prestack, tiro 27 (FFID 138), 96 traços, janela 0,5–2,5 s, wavelet estimada espectralmente (fase zero).

## Estrutura

```
├── Final_Hiperparam_Selection_Training.ipynb   # treino do ensemble e avaliação no teste
├── Final_Hiperparam_Selection_Results.ipynb    # robustez em α, synthetic2, dado real, custo
├── ga/                                         # GA e IRLS (MATLAB) para gerar os rótulos
└── data/                                       # datasets e rótulos do GA
```

Ajuste os caminhos no início dos notebooks se a sua estrutura for diferente.

## Como rodar

1. Gere os rótulos com o GA (`ga/`) ou use os já disponíveis em `data/`.
2. Rode `Final_Hiperparam_Selection_Training.ipynb` para treinar o ensemble.
3. Rode `Final_Hiperparam_Selection_Results.ipynb` para as análises e figuras.

Dependências: Python 3, TensorFlow/Keras, NumPy, SciPy, Matplotlib. Para o GA, MATLAB.

## Resultados principais

| Teste | Resultado |
|---|---|
| Teste sintético (192 traços) | PCC mediana: CNN 0,947 × GA 0,954; CNN a até 0,01 do GA em 82% dos traços |
| Erro dos parâmetros | MAE p = 0,115; MAE λ = 0,114 (escala original) |
| synthetic2 | PCC mediana: CNN 0,994 × fixo (p = 2, λ = 0,4) 0,979; CNN melhor em 19 de 20 traços |
| Custo | CNN ≈ 11 ms/traço × GA ≈ 29 min/traço. Tiro de 96 traços: 6,6 min × 46 h (incluindo o IRLS) |

A CNN fica um pouco abaixo do GA (diferença mediana −0,0014, Wilcoxon p < 0,001), mas muito mais rápida.

## Limitações

- A CNN herda os erros do GA: se o GA cai em mínimo local, a rede aprende o rótulo ruim.
- A generalização para outros dados é limitada. No dado real, λ se adapta ao ruído, mas p não segue a intuição física.
- A incerteza do ensemble acompanha o erro de λ, mas não o de p.

## Próximos passos

- Expandir o conjunto de treino.
- Usar grid search como professor no lugar do GA.
- Aplicar à deconvolução up-down 1D.

## Autor

Pedro, mestrado no DCA/UFRN, LAPPS.

# Experimentos com MLP Backpropagation – Dry Bean Dataset

Este projeto implementa experimentos com uma Rede Neural MLP Backpropagation aplicada à classificação multiclasse da base **Dry Bean Dataset**. O objetivo é classificar grãos de feijão seco em sete classes a partir de 16 atributos numéricos extraídos de imagens.

## Tecnologias utilizadas

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

## Estrutura do projeto

```text
.
├── dados/
│   └── Dry_Bean_Dataset.xlsx
├── graficos/
├── resultados/
├── main.py
├── utils.py
├── q1_inicializacao.py
├── q2_hiperparametros.py
├── q3_topologias.py
├── q4_quantidade_dados.py
├── q5_atributos.py
├── q6_validacao_inicial.py
└── q7_validacao_cruzada.py
```

## Etapas dos experimentos

* **Questão 1:** avalia diferentes inicializações dos pesos.
* **Questão 2:** testa combinações de taxa de aprendizado e momentum.
* **Questão 3:** avalia diferentes topologias da MLP.
* **Questão 4:** analisa o impacto da quantidade de dados de treinamento.
* **Questão 5:** avalia a seleção de atributos com SelectKBest.
* **Questão 6:** testa as melhores configurações no conjunto de teste.
* **Questão 7:** aplica validação cruzada estratificada com 5 folds.

## Como executar

Instale as dependências:

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl
```

Coloque a base no caminho:

```text
dados/Dry_Bean_Dataset.xlsx
```

Execute o programa principal:

```bash
python main.py
```

Depois, escolha no menu a questão que deseja executar.

## Ordem recomendada

```text
1 → 2 → 3 → 4 → 5 → 6 → 7
```

Algumas questões dependem dos resultados gerados nas etapas anteriores.

## Modelo final

A melhor configuração encontrada foi:

```text
Topologia: (100,)
Função de ativação: ReLU
Learning rate: 0.1
Momentum: 0.9
Épocas: 50
Atributos selecionados: 14
```

Resultados principais:

```text
Acurácia no teste: 0.919687
F1-score no teste: 0.919087
Acurácia média na validação cruzada: 0.928220
F1-score médio na validação cruzada: 0.928319
```

## Conclusão

A MLP apresentou bom desempenho na classificação da base Dry Bean Dataset, com resultados estáveis e bom equilíbrio entre acurácia, F1-score e custo computacional.

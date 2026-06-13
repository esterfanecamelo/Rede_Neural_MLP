import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

from utils import PASTA_RESULTADOS, PASTA_GRAFICOS


def executar_questao1(dados):
    """
    Questão 1 - Exploração Inicial:
    Avalia pesos iniciais diferentes e funções de ativação.

    Usa apenas o conjunto de treinamento, conforme o enunciado.
    """

    X_train = dados["X_train"]
    y_train = dados["y_train"]
    classes = dados["classes"]

    seeds = [1, 2, 3, 4, 5]
    epochs = 50

    resultados = []
    loss_curves = {}
    accuracy_curves = {}

    for seed in seeds:
        print(f"\nTreinando MLP com random_state = {seed}")

        mlp = MLPClassifier(
            hidden_layer_sizes=(50,),
            activation="relu",
            solver="sgd",
            learning_rate_init=0.01,
            momentum=0.9,
            max_iter=1,
            random_state=seed,
            warm_start=True
        )

        losses = []
        accuracies = []

        for epoch in range(epochs):
            mlp.partial_fit(X_train, y_train, classes=classes)

            y_train_pred = mlp.predict(X_train)

            loss_epoch = mlp.loss_
            accuracy_epoch = accuracy_score(y_train, y_train_pred)

            losses.append(loss_epoch)
            accuracies.append(accuracy_epoch)

        loss_curves[seed] = losses
        accuracy_curves[seed] = accuracies

        resultados.append({
            "random_state": seed,
            "loss_final": losses[-1],
            "acuracia_final_treinamento": accuracies[-1],
            "epocas": epochs
        })

        print(f"Loss final: {losses[-1]:.6f}")
        print(f"Acurácia final treinamento: {accuracies[-1]:.6f}")

    salvar_resultados_questao1(resultados)
    gerar_grafico_loss(loss_curves, seeds)
    gerar_grafico_acuracia(accuracy_curves, seeds)


def salvar_resultados_questao1(resultados):
    df_resultados = pd.DataFrame(resultados)

    caminho_csv = os.path.join(PASTA_RESULTADOS, "questao1_resultados.csv")
    df_resultados.to_csv(caminho_csv, index=False)

    print("\nTabela de resultados da Questão 1:")
    print(df_resultados)
    print(f"\nTabela salva em: {caminho_csv}")


def gerar_grafico_loss(loss_curves, seeds):
    plt.figure(figsize=(10, 6))

    for seed in seeds:
        plt.plot(loss_curves[seed], label=f"Seed {seed}")

    plt.title("Questão 1 - Curvas de Loss para diferentes inicializações")
    plt.xlabel("Épocas")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    
    plt.yticks(np.arange(0.1, 1.2, 0.1))
    plt.xticks(np.arange(0, 51, 5))
    
    caminho = os.path.join(PASTA_GRAFICOS, "questao1_curvas_loss.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico de loss salvo em: {caminho}")


def gerar_grafico_acuracia(accuracy_curves, seeds):
    plt.figure(figsize=(10, 6))

    for seed in seeds:
        plt.plot(accuracy_curves[seed], label=f"Seed {seed}")

    plt.title("Questão 1 - Curvas de Acurácia para diferentes inicializações")
    plt.xlabel("Épocas")
    plt.ylabel("Acurácia no treinamento")
    plt.legend()
    plt.grid(True)
    
    plt.xticks(np.arange(0, 51, 5))

    caminho = os.path.join(PASTA_GRAFICOS, "questao1_curvas_acuracia.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico de acurácia salvo em: {caminho}")
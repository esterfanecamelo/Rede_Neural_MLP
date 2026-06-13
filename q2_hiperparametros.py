import os
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

from utils import PASTA_RESULTADOS, PASTA_GRAFICOS


def executar_questao2(dados):
    """
    Questão 2 - Exploração de Hiperparâmetros:
    Avalia a influência da taxa de aprendizado e do termo momento.

    Mantém a mesma topologia da Questão 1:
    - 1 camada oculta com 50 neurônios
    - ReLU
    - SGD
    - 50 épocas
    """

    X_train = dados["X_train"]
    y_train = dados["y_train"]

    learning_rates = [0.001, 0.01, 0.1, 0.5]
    momentums = [0.5, 0.7, 0.9]

    epochs = 50

    resultados = []
    loss_curves = {}

    for lr in learning_rates:
        for momentum in momentums:
            nome_config = f"lr={lr}, momentum={momentum}"

            print(f"\nTreinando configuração: {nome_config}")

            mlp = MLPClassifier(
                hidden_layer_sizes=(50,),
                activation="relu",
                solver="sgd",
                learning_rate_init=lr,
                momentum=momentum,
                max_iter=epochs,
                random_state=42
            )

            inicio = time.time()

            mlp.fit(X_train, y_train)

            fim = time.time()
            tempo_treinamento = fim - inicio

            y_train_pred = mlp.predict(X_train)

            loss_final = mlp.loss_
            acuracia_final = accuracy_score(y_train, y_train_pred)

            # Verifica se atingiu o critério loss <= 0.001
            epoca_convergencia = None

            for indice, loss in enumerate(mlp.loss_curve_):
                if loss <= 0.001:
                    epoca_convergencia = indice + 1
                    break

            resultados.append({
                "learning_rate": lr,
                "momentum": momentum,
                "loss_final": loss_final,
                "acuracia_treinamento": acuracia_final,
                "epocas_executadas": mlp.n_iter_,
                "atingiu_loss_0_001": epoca_convergencia is not None,
                "epoca_loss_0_001": epoca_convergencia,
                "tempo_segundos": tempo_treinamento
            })

            loss_curves[nome_config] = mlp.loss_curve_

            print(f"Loss final: {loss_final:.6f}")
            print(f"Acurácia treinamento: {acuracia_final:.6f}")
            print(f"Épocas executadas: {mlp.n_iter_}")
            print(f"Tempo: {tempo_treinamento:.2f} segundos")

            if epoca_convergencia is not None:
                print(f"Atingiu loss <= 0.001 na época {epoca_convergencia}")
            else:
                print("Não atingiu loss <= 0.001")

    salvar_resultados_questao2(resultados)
    gerar_grafico_loss_questao2(loss_curves)


def salvar_resultados_questao2(resultados):
    df_resultados = pd.DataFrame(resultados)

    caminho_csv = os.path.join(PASTA_RESULTADOS, "questao2_resultados.csv")
    df_resultados.to_csv(caminho_csv, index=False)

    print("\nTabela de resultados da Questão 2:")
    print(df_resultados)
    print(f"\nTabela salva em: {caminho_csv}")

    melhor = df_resultados.sort_values(
        by=["loss_final", "acuracia_treinamento"],
        ascending=[True, False]
    ).iloc[0]

    caminho_melhor = os.path.join(PASTA_RESULTADOS, "questao2_melhor_configuracao.csv")
    melhor.to_frame().T.to_csv(caminho_melhor, index=False)

    print("\nMelhor configuração encontrada:")
    print(melhor)
    print(f"\nMelhor configuração salva em: {caminho_melhor}")


def gerar_grafico_loss_questao2(loss_curves):
    plt.figure(figsize=(12, 7))

    for nome_config, curva in loss_curves.items():
        plt.plot(curva, label=nome_config)

    plt.title("Questão 2 - Curvas de Loss por Taxa de Aprendizado e Momento")
    plt.xlabel("Épocas")
    plt.ylabel("Loss")

    plt.xticks(range(0, 51, 5))

    plt.legend(fontsize=8)
    plt.grid(True)

    caminho = os.path.join(PASTA_GRAFICOS, "questao2_curvas_loss.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico de loss salvo em: {caminho}")
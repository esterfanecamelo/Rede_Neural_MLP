import os
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    log_loss
)

from utils import PASTA_RESULTADOS, PASTA_GRAFICOS


def executar_questao3(dados):
    """
    Questão 3 - Topologia da Rede:
    Avalia a influência do número de camadas ocultas e do número de neurônios.

    Nesta etapa usamos:
    - conjunto de treinamento para ajustar os pesos;
    - conjunto de validação para avaliar generalização;
    - conjunto de teste reservado para etapas futuras.
    """

    X_train = dados["X_train"]
    y_train = dados["y_train"]
    X_val = dados["X_val"]
    y_val = dados["y_val"]
    classes = dados["classes"]

    # Melhores hiperparâmetros escolhidos na Questão 2
    learning_rate = 0.1
    momentum = 0.9
    epochs = 50

    topologias = gerar_topologias()

    resultados = []
    curvas_treino = {}
    curvas_validacao = {}

    for topologia in topologias:
        print(f"\nTreinando topologia: {topologia}")

        mlp = MLPClassifier(
            hidden_layer_sizes=topologia,
            activation="relu",
            solver="sgd",
            learning_rate_init=learning_rate,
            momentum=momentum,
            max_iter=1,
            random_state=42,
            warm_start=True
        )

        train_losses = []
        val_losses = []

        inicio = time.time()

        for epoch in range(epochs):
            mlp.partial_fit(X_train, y_train, classes=classes)

            train_loss = mlp.loss_

            y_val_proba = mlp.predict_proba(X_val)
            val_loss = log_loss(y_val, y_val_proba, labels=classes)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

        fim = time.time()
        tempo_treinamento = fim - inicio

        y_train_pred = mlp.predict(X_train)
        y_val_pred = mlp.predict(X_val)

        acc_train = accuracy_score(y_train, y_train_pred)
        acc_val = accuracy_score(y_val, y_val_pred)

        f1_train = f1_score(y_train, y_train_pred, average="weighted")
        f1_val = f1_score(y_val, y_val_pred, average="weighted")

        precision_val = precision_score(
            y_val,
            y_val_pred,
            average="weighted",
            zero_division=0
        )

        recall_val = recall_score(
            y_val,
            y_val_pred,
            average="weighted",
            zero_division=0
        )

        label_topologia = str(topologia)

        curvas_treino[label_topologia] = train_losses
        curvas_validacao[label_topologia] = val_losses

        resultados.append({
            "topologia": label_topologia,
            "quantidade_camadas_ocultas": len(topologia),
            "neuronios_por_camada": topologia[0],
            "learning_rate": learning_rate,
            "momentum": momentum,
            "loss_treinamento_final": train_losses[-1],
            "loss_validacao_final": val_losses[-1],
            "acuracia_treinamento": acc_train,
            "acuracia_validacao": acc_val,
            "f1_treinamento": f1_train,
            "f1_validacao": f1_val,
            "precisao_validacao": precision_val,
            "revocacao_validacao": recall_val,
            "tempo_segundos": tempo_treinamento,
            "epocas": epochs
        })

        print(f"Loss treino final: {train_losses[-1]:.6f}")
        print(f"Loss validação final: {val_losses[-1]:.6f}")
        print(f"Acurácia validação: {acc_val:.6f}")
        print(f"F1 validação: {f1_val:.6f}")
        print(f"Tempo: {tempo_treinamento:.2f} segundos")

    salvar_resultados_questao3(resultados, curvas_treino, curvas_validacao)


def gerar_topologias():
    """
    Gera 30 topologias:
    - 1 camada oculta, de 10 a 100 neurônios;
    - 2 camadas ocultas, de 10 a 100 neurônios cada;
    - 3 camadas ocultas, de 10 a 100 neurônios cada.
    """

    topologias = []

    for neuronios in range(10, 101, 10):
        topologias.append((neuronios,))

    for neuronios in range(10, 101, 10):
        topologias.append((neuronios, neuronios))

    for neuronios in range(10, 101, 10):
        topologias.append((neuronios, neuronios, neuronios))

    return topologias


def salvar_resultados_questao3(resultados, curvas_treino, curvas_validacao):
    df_resultados = pd.DataFrame(resultados)

    caminho_csv = os.path.join(PASTA_RESULTADOS, "questao3_resultados.csv")
    df_resultados.to_csv(caminho_csv, index=False)

    print("\nTabela de resultados da Questão 3:")
    print(df_resultados)
    print(f"\nTabela salva em: {caminho_csv}")

    df_top4 = df_resultados.sort_values(
        by=[
            "f1_validacao",
            "acuracia_validacao",
            "loss_validacao_final",
            "tempo_segundos"
        ],
        ascending=[False, False, True, True]
    ).head(4)

    caminho_top4 = os.path.join(PASTA_RESULTADOS, "questao3_top4.csv")
    df_top4.to_csv(caminho_top4, index=False)

    print("\nQuatro melhores topologias:")
    print(df_top4)
    print(f"\nTop 4 salvo em: {caminho_top4}")

    gerar_grafico_f1_por_camadas(df_resultados)
    gerar_grafico_loss_validacao_por_camadas(df_resultados)
    gerar_grafico_tempo_top4(df_top4)
    gerar_grafico_loss_treino_top4(df_top4, curvas_treino)
    gerar_grafico_loss_validacao_top4(df_top4, curvas_validacao)


def gerar_grafico_f1_por_camadas(df_resultados):
    """
    Gráfico melhorado:
    Mostra o F1-score em linhas, separando 1, 2 e 3 camadas.
    """

    plt.figure(figsize=(10, 6))

    for qtd_camadas in sorted(df_resultados["quantidade_camadas_ocultas"].unique()):
        df_filtrado = df_resultados[
            df_resultados["quantidade_camadas_ocultas"] == qtd_camadas
        ]

        plt.plot(
            df_filtrado["neuronios_por_camada"],
            df_filtrado["f1_validacao"],
            marker="o",
            label=f"{qtd_camadas} camada(s)"
        )

    plt.title("Questão 3 - F1-score de validação por neurônios e camadas")
    plt.xlabel("Número de neurônios por camada")
    plt.ylabel("F1-score de validação")

    plt.xticks(range(10, 101, 10))

    # Zoom para enxergar diferenças pequenas
    plt.ylim(0.915, 0.935)

    plt.legend()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(
        PASTA_GRAFICOS,
        "questao3_f1_por_neuronios_e_camadas.png"
    )

    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico de F1-score salvo em: {caminho}")


def gerar_grafico_loss_validacao_por_camadas(df_resultados):
    """
    Gráfico da loss de validação separando as redes por quantidade de camadas.
    Ajuda a analisar generalização e possíveis sinais de overfitting.
    """

    plt.figure(figsize=(10, 6))

    for qtd_camadas in sorted(df_resultados["quantidade_camadas_ocultas"].unique()):
        df_filtrado = df_resultados[
            df_resultados["quantidade_camadas_ocultas"] == qtd_camadas
        ]

        plt.plot(
            df_filtrado["neuronios_por_camada"],
            df_filtrado["loss_validacao_final"],
            marker="o",
            label=f"{qtd_camadas} camada(s)"
        )

    plt.title("Questão 3 - Loss de validação por neurônios e camadas")
    plt.xlabel("Número de neurônios por camada")
    plt.ylabel("Loss de validação")

    plt.xticks(range(10, 101, 10))
    plt.legend()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(
        PASTA_GRAFICOS,
        "questao3_loss_validacao_por_neuronios_e_camadas.png"
    )

    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico de loss de validação salvo em: {caminho}")


def gerar_grafico_tempo_top4(df_top4):
    """
    Gráfico de tempo apenas das 4 melhores topologias.
    Evita distorção causada por redes muito pesadas.
    """

    plt.figure(figsize=(8, 5))

    plt.bar(
        df_top4["topologia"],
        df_top4["tempo_segundos"]
    )

    plt.title("Questão 3 - Tempo de treinamento das 4 melhores topologias")
    plt.xlabel("Topologia")
    plt.ylabel("Tempo de treinamento (s)")
    plt.grid(axis="y", alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao3_tempo_top4.png")

    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico de tempo salvo em: {caminho}")


def gerar_grafico_loss_treino_top4(df_top4, curvas_treino):
    """
    Curvas de loss de treinamento apenas das 4 melhores topologias.
    """

    plt.figure(figsize=(10, 6))

    for _, row in df_top4.iterrows():
        topologia = row["topologia"]
        plt.plot(
            curvas_treino[topologia],
            label=topologia
        )

    plt.title("Questão 3 - Loss de treinamento das 4 melhores topologias")
    plt.xlabel("Épocas")
    plt.ylabel("Loss de treinamento")
    plt.xticks(range(0, 51, 5))
    plt.legend()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(
        PASTA_GRAFICOS,
        "questao3_loss_treinamento_top4.png"
    )

    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico de loss de treinamento salvo em: {caminho}")


def gerar_grafico_loss_validacao_top4(df_top4, curvas_validacao):
    """
    Curvas de loss de validação apenas das 4 melhores topologias.
    """

    plt.figure(figsize=(10, 6))

    for _, row in df_top4.iterrows():
        topologia = row["topologia"]
        plt.plot(
            curvas_validacao[topologia],
            label=topologia
        )

    plt.title("Questão 3 - Loss de validação das 4 melhores topologias")
    plt.xlabel("Épocas")
    plt.ylabel("Loss de validação")
    plt.xticks(range(0, 51, 5))
    plt.legend()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(
        PASTA_GRAFICOS,
        "questao3_loss_validacao_top4.png"
    )

    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico de loss de validação salvo em: {caminho}")
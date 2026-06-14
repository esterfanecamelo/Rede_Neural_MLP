import os
import ast
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss

from utils import PASTA_RESULTADOS, PASTA_GRAFICOS


def carregar_melhor_topologia_q3():
    caminho = os.path.join(PASTA_RESULTADOS, "questao3_top4.csv")

    if not os.path.exists(caminho):
        print("Arquivo questao3_top4.csv não encontrado. Usando topologia padrão (100,).")
        return (100,), 0.1, 0.9

    df = pd.read_csv(caminho)
    melhor = df.iloc[0]

    topologia = ast.literal_eval(melhor["topologia"])
    learning_rate = float(melhor["learning_rate"])
    momentum = float(melhor["momentum"])

    return topologia, learning_rate, momentum


def executar_questao4(dados):
    """
    Questão 4 - Influência da quantidade de dados de treinamento.

    Usa a melhor topologia da Questão 3 e varia a quantidade de exemplos
    usados para treinar a rede: 20%, 40%, 60%, 80% e 100%.
    """

    X_train_raw = dados["X_train_raw"]
    X_val_raw = dados["X_val_raw"]
    y_train = dados["y_train"]
    y_val = dados["y_val"]
    classes = dados["classes"]

    topologia, learning_rate, momentum = carregar_melhor_topologia_q3()

    print("\nQuestão 4 - Configuração base")
    print("Topologia:", topologia)
    print("Learning rate:", learning_rate)
    print("Momentum:", momentum)

    percentuais = [0.2, 0.4, 0.6, 0.8, 1.0]
    epochs = 50

    resultados = []
    curvas_f1 = []
    curvas_loss = []

    for percentual in percentuais:
        print(f"\nTreinando com {int(percentual * 100)}% dos dados de treinamento...")

        if percentual < 1.0:
            X_sub_raw, _, y_sub, _ = train_test_split(
                X_train_raw,
                y_train,
                train_size=percentual,
                random_state=42,
                stratify=y_train
            )
        else:
            X_sub_raw = X_train_raw
            y_sub = y_train

        scaler = StandardScaler()
        X_sub = scaler.fit_transform(X_sub_raw)
        X_val = scaler.transform(X_val_raw)

        mlp = MLPClassifier(
            hidden_layer_sizes=topologia,
            activation="relu",
            solver="sgd",
            learning_rate_init=learning_rate,
            momentum=momentum,
            max_iter=epochs,
            random_state=42
        )

        inicio = time.time()
        mlp.fit(X_sub, y_sub)
        tempo = time.time() - inicio

        y_train_pred = mlp.predict(X_sub)
        y_val_pred = mlp.predict(X_val)

        y_train_proba = mlp.predict_proba(X_sub)
        y_val_proba = mlp.predict_proba(X_val)

        loss_train = log_loss(y_sub, y_train_proba, labels=classes)
        loss_val = log_loss(y_val, y_val_proba, labels=classes)

        acc_train = accuracy_score(y_sub, y_train_pred)
        acc_val = accuracy_score(y_val, y_val_pred)

        f1_train = f1_score(y_sub, y_train_pred, average="weighted")
        f1_val = f1_score(y_val, y_val_pred, average="weighted")

        resultados.append({
            "percentual_treinamento": int(percentual * 100),
            "quantidade_amostras": len(y_sub),
            "topologia": str(topologia),
            "learning_rate": learning_rate,
            "momentum": momentum,
            "loss_treinamento": loss_train,
            "loss_validacao": loss_val,
            "acuracia_treinamento": acc_train,
            "acuracia_validacao": acc_val,
            "f1_treinamento": f1_train,
            "f1_validacao": f1_val,
            "tempo_segundos": tempo,
            "epocas": mlp.n_iter_
        })

        curvas_f1.append((int(percentual * 100), f1_val))
        curvas_loss.append((int(percentual * 100), loss_val))

        print(f"Loss validação: {loss_val:.6f}")
        print(f"Acurácia validação: {acc_val:.6f}")
        print(f"F1 validação: {f1_val:.6f}")
        print(f"Tempo: {tempo:.2f} segundos")

    salvar_resultados_questao4(resultados)


def salvar_resultados_questao4(resultados):
    df_resultados = pd.DataFrame(resultados)

    caminho_csv = os.path.join(PASTA_RESULTADOS, "questao4_resultados.csv")
    df_resultados.to_csv(caminho_csv, index=False)

    print("\nTabela de resultados da Questão 4:")
    print(df_resultados)
    print(f"\nTabela salva em: {caminho_csv}")

    gerar_grafico_acuracia_q4(df_resultados)
    gerar_grafico_f1_q4(df_resultados)
    gerar_grafico_loss_q4(df_resultados)
    gerar_grafico_tempo_q4(df_resultados)


def gerar_grafico_acuracia_q4(df):
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["percentual_treinamento"],
        df["acuracia_validacao"],
        marker="o"
    )

    plt.title("Questão 4 - Acurácia por quantidade de dados")
    plt.xlabel("Percentual dos dados de treinamento")
    plt.ylabel("Acurácia de validação")
    plt.xticks([20, 40, 60, 80, 100])
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao4_acuracia_quantidade_dados.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")


def gerar_grafico_f1_q4(df):
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["percentual_treinamento"],
        df["f1_validacao"],
        marker="o"
    )

    plt.title("Questão 4 - F1-score por quantidade de dados")
    plt.xlabel("Percentual dos dados de treinamento")
    plt.ylabel("F1-score de validação")
    plt.xticks([20, 40, 60, 80, 100])
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao4_f1_quantidade_dados.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")


def gerar_grafico_loss_q4(df):
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["percentual_treinamento"],
        df["loss_validacao"],
        marker="o"
    )

    plt.title("Questão 4 - Loss por quantidade de dados")
    plt.xlabel("Percentual dos dados de treinamento")
    plt.ylabel("Loss de validação")
    plt.xticks([20, 40, 60, 80, 100])
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao4_loss_quantidade_dados.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")


def gerar_grafico_tempo_q4(df):
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["percentual_treinamento"],
        df["tempo_segundos"],
        marker="o"
    )

    plt.title("Questão 4 - Tempo por quantidade de dados")
    plt.xlabel("Percentual dos dados de treinamento")
    plt.ylabel("Tempo de treinamento (s)")
    plt.xticks([20, 40, 60, 80, 100])
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao4_tempo_quantidade_dados.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")
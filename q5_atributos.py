import os
import ast
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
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


def executar_questao5(dados):
    """
    Questão 5 - Influência dos atributos.

    Avalia o impacto da quantidade de atributos usados no treinamento.
    Usa SelectKBest para selecionar os melhores atributos.
    """

    X_train_raw = dados["X_train_raw"]
    X_val_raw = dados["X_val_raw"]
    y_train = dados["y_train"]
    y_val = dados["y_val"]
    classes = dados["classes"]
    feature_names = dados["feature_names"]

    topologia, learning_rate, momentum = carregar_melhor_topologia_q3()

    print("\nQuestão 5 - Configuração base")
    print("Topologia:", topologia)
    print("Learning rate:", learning_rate)
    print("Momentum:", momentum)

    quantidades_atributos = [16, 14, 12, 10, 8]
    epochs = 50

    resultados = []

    for k in quantidades_atributos:
        print(f"\nTreinando com {k} atributos...")

        if k == len(feature_names):
            X_train_sel = X_train_raw.values
            X_val_sel = X_val_raw.values
            atributos_usados = feature_names
        else:
            seletor = SelectKBest(score_func=f_classif, k=k)
            X_train_sel = seletor.fit_transform(X_train_raw, y_train)
            X_val_sel = seletor.transform(X_val_raw)

            indices = seletor.get_support(indices=True)
            atributos_usados = [feature_names[i] for i in indices]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_sel)
        X_val = scaler.transform(X_val_sel)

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
        mlp.fit(X_train, y_train)
        tempo = time.time() - inicio

        y_train_pred = mlp.predict(X_train)
        y_val_pred = mlp.predict(X_val)

        y_train_proba = mlp.predict_proba(X_train)
        y_val_proba = mlp.predict_proba(X_val)

        loss_train = log_loss(y_train, y_train_proba, labels=classes)
        loss_val = log_loss(y_val, y_val_proba, labels=classes)

        acc_train = accuracy_score(y_train, y_train_pred)
        acc_val = accuracy_score(y_val, y_val_pred)

        f1_train = f1_score(y_train, y_train_pred, average="weighted")
        f1_val = f1_score(y_val, y_val_pred, average="weighted")

        resultados.append({
            "quantidade_atributos": k,
            "atributos_usados": ", ".join(atributos_usados),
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

        print(f"Atributos usados: {atributos_usados}")
        print(f"Loss validação: {loss_val:.6f}")
        print(f"Acurácia validação: {acc_val:.6f}")
        print(f"F1 validação: {f1_val:.6f}")
        print(f"Tempo: {tempo:.2f} segundos")

    salvar_resultados_questao5(resultados)


def salvar_resultados_questao5(resultados):
    df_resultados = pd.DataFrame(resultados)

    caminho_csv = os.path.join(PASTA_RESULTADOS, "questao5_resultados.csv")
    df_resultados.to_csv(caminho_csv, index=False)

    print("\nTabela de resultados da Questão 5:")
    print(df_resultados)
    print(f"\nTabela salva em: {caminho_csv}")
    
    melhor = df_resultados.sort_values(
        by=[
            "f1_validacao",
            "acuracia_validacao",
            "loss_validacao",
            "tempo_segundos"
        ],
        ascending=[False, False, True, True]
    ).iloc[0]
    
    caminho_melhor = os.path.join(PASTA_RESULTADOS, "questao5_melhor_atributos.csv")
    melhor.to_frame().T.to_csv(caminho_melhor, index=False)

    print("\nMelhor configuração de atributos da Questão 5:")
    print(melhor)
    print(f"\nMelhor configuração salva em: {caminho_melhor}")

    gerar_grafico_acuracia_q5(df_resultados)
    gerar_grafico_f1_q5(df_resultados)
    gerar_grafico_loss_q5(df_resultados)
    gerar_grafico_tempo_q5(df_resultados)


def gerar_grafico_acuracia_q5(df):
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["quantidade_atributos"],
        df["acuracia_validacao"],
        marker="o"
    )

    plt.title("Questão 5 - Acurácia por quantidade de atributos")
    plt.xlabel("Quantidade de atributos")
    plt.ylabel("Acurácia de validação")
    plt.xticks(df["quantidade_atributos"])
    plt.gca().invert_xaxis()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao5_acuracia_atributos.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")


def gerar_grafico_f1_q5(df):
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["quantidade_atributos"],
        df["f1_validacao"],
        marker="o"
    )

    plt.title("Questão 5 - F1-score por quantidade de atributos")
    plt.xlabel("Quantidade de atributos")
    plt.ylabel("F1-score de validação")
    plt.xticks(df["quantidade_atributos"])
    plt.gca().invert_xaxis()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao5_f1_atributos.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")


def gerar_grafico_loss_q5(df):
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["quantidade_atributos"],
        df["loss_validacao"],
        marker="o"
    )

    plt.title("Questão 5 - Loss por quantidade de atributos")
    plt.xlabel("Quantidade de atributos")
    plt.ylabel("Loss de validação")
    plt.xticks(df["quantidade_atributos"])
    plt.gca().invert_xaxis()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao5_loss_atributos.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")


def gerar_grafico_tempo_q5(df):
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["quantidade_atributos"],
        df["tempo_segundos"],
        marker="o"
    )

    plt.title("Questão 5 - Tempo por quantidade de atributos")
    plt.xlabel("Quantidade de atributos")
    plt.ylabel("Tempo de treinamento (s)")
    plt.xticks(df["quantidade_atributos"])
    plt.gca().invert_xaxis()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao5_tempo_atributos.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")
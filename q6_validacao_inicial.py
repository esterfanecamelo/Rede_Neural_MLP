import os
import ast
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    log_loss
)

from utils import PASTA_RESULTADOS, PASTA_GRAFICOS


def carregar_top4_q3():
    caminho = os.path.join(PASTA_RESULTADOS, "questao3_top4.csv")

    if not os.path.exists(caminho):
        print("Arquivo questao3_top4.csv não encontrado. Usando configurações padrão.")
        return [
            {"topologia": (100,), "learning_rate": 0.1, "momentum": 0.9},
            {"topologia": (80,), "learning_rate": 0.1, "momentum": 0.9},
            {"topologia": (40, 40), "learning_rate": 0.1, "momentum": 0.9},
            {"topologia": (100, 100, 100), "learning_rate": 0.1, "momentum": 0.9},
        ]

    df = pd.read_csv(caminho)

    configs = []

    for _, row in df.iterrows():
        configs.append({
            "topologia": ast.literal_eval(row["topologia"]),
            "learning_rate": float(row["learning_rate"]),
            "momentum": float(row["momentum"])
        })

    return configs


def carregar_melhor_q5():
    caminho = os.path.join(PASTA_RESULTADOS, "questao5_melhor_atributos.csv")

    if not os.path.exists(caminho):
        print("Arquivo questao5_melhor_atributos.csv não encontrado. Usando todos os atributos.")
        return None

    df = pd.read_csv(caminho)
    melhor = df.iloc[0]

    return int(melhor["quantidade_atributos"])


def preparar_atributos_q6(dados, k_atributos):
    X_train_raw = dados["X_train_raw"]
    X_test_raw = dados["X_test_raw"]

    y_train = dados["y_train"]

    feature_names = dados["feature_names"]

    if k_atributos is None or k_atributos == len(feature_names):
        X_train_sel = X_train_raw.values
        X_test_sel = X_test_raw.values
        atributos_usados = feature_names
    else:
        seletor = SelectKBest(score_func=f_classif, k=k_atributos)

        X_train_sel = seletor.fit_transform(X_train_raw, y_train)
        X_test_sel = seletor.transform(X_test_raw)

        indices = seletor.get_support(indices=True)
        atributos_usados = [feature_names[i] for i in indices]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_sel)
    X_test = scaler.transform(X_test_sel)

    return X_train, X_test, atributos_usados


def executar_questao6(dados):
    """
    Questão 6 - Validação inicial.

    Avalia as quatro melhores topologias da Questão 3 no conjunto de teste,
    utilizando a melhor quantidade de atributos escolhida na Questão 5.
    """

    y_train = dados["y_train"]
    y_test = dados["y_test"]
    classes = dados["classes"]

    configs = carregar_top4_q3()
    k_atributos = carregar_melhor_q5()

    X_train, X_test, atributos_usados = preparar_atributos_q6(dados, k_atributos)

    print("\nQuestão 6 - Configuração de atributos usada")
    print("Quantidade de atributos:", len(atributos_usados))
    print("Atributos usados:", atributos_usados)

    epochs = 50

    resultados = []

    curvas_train_loss = {}
    curvas_test_loss = {}
    curvas_train_acc = {}
    curvas_test_acc = {}

    for indice, config in enumerate(configs, start=1):
        modelo_nome = f"Modelo {indice}"

        topologia = config["topologia"]
        learning_rate = config["learning_rate"]
        momentum = config["momentum"]

        print(f"\nTreinando {modelo_nome}: topologia={topologia}, lr={learning_rate}, momentum={momentum}")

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
        test_losses = []
        train_accuracies = []
        test_accuracies = []

        inicio = time.time()

        for epoch in range(epochs):
            mlp.partial_fit(X_train, y_train, classes=classes)

            y_train_pred_epoch = mlp.predict(X_train)
            y_test_pred_epoch = mlp.predict(X_test)

            y_train_proba_epoch = mlp.predict_proba(X_train)
            y_test_proba_epoch = mlp.predict_proba(X_test)

            train_loss_epoch = log_loss(y_train, y_train_proba_epoch, labels=classes)
            test_loss_epoch = log_loss(y_test, y_test_proba_epoch, labels=classes)

            train_acc_epoch = accuracy_score(y_train, y_train_pred_epoch)
            test_acc_epoch = accuracy_score(y_test, y_test_pred_epoch)

            train_losses.append(train_loss_epoch)
            test_losses.append(test_loss_epoch)
            train_accuracies.append(train_acc_epoch)
            test_accuracies.append(test_acc_epoch)

        tempo = time.time() - inicio

        y_train_pred = mlp.predict(X_train)
        y_test_pred = mlp.predict(X_test)

        y_train_proba = mlp.predict_proba(X_train)
        y_test_proba = mlp.predict_proba(X_test)

        loss_train = log_loss(y_train, y_train_proba, labels=classes)
        loss_test = log_loss(y_test, y_test_proba, labels=classes)

        acc_train = accuracy_score(y_train, y_train_pred)
        acc_test = accuracy_score(y_test, y_test_pred)

        f1_train = f1_score(y_train, y_train_pred, average="weighted")
        f1_test = f1_score(y_test, y_test_pred, average="weighted")

        precision_test = precision_score(
            y_test,
            y_test_pred,
            average="weighted",
            zero_division=0
        )

        recall_test = recall_score(
            y_test,
            y_test_pred,
            average="weighted",
            zero_division=0
        )

        resultados.append({
            "modelo": modelo_nome,
            "topologia": str(topologia),
            "learning_rate": learning_rate,
            "momentum": momentum,
            "quantidade_atributos": len(atributos_usados),
            "atributos_usados": ", ".join(atributos_usados),
            "loss_treinamento": loss_train,
            "loss_teste": loss_test,
            "acuracia_treinamento": acc_train,
            "acuracia_teste": acc_test,
            "f1_treinamento": f1_train,
            "f1_teste": f1_test,
            "precisao_teste": precision_test,
            "revocacao_teste": recall_test,
            "tempo_segundos": tempo,
            "epocas": epochs
        })

        curvas_train_loss[modelo_nome] = train_losses
        curvas_test_loss[modelo_nome] = test_losses
        curvas_train_acc[modelo_nome] = train_accuracies
        curvas_test_acc[modelo_nome] = test_accuracies

        print(f"Loss teste: {loss_test:.6f}")
        print(f"Acurácia teste: {acc_test:.6f}")
        print(f"F1 teste: {f1_test:.6f}")
        print(f"Tempo: {tempo:.2f} segundos")

    salvar_resultados_questao6(
        resultados,
        curvas_train_loss,
        curvas_test_loss,
        curvas_train_acc,
        curvas_test_acc
    )


def salvar_resultados_questao6(
    resultados,
    curvas_train_loss,
    curvas_test_loss,
    curvas_train_acc,
    curvas_test_acc
):
    df_resultados = pd.DataFrame(resultados)

    caminho_csv = os.path.join(PASTA_RESULTADOS, "questao6_resultados.csv")
    df_resultados.to_csv(caminho_csv, index=False)

    print("\nTabela de resultados da Questão 6:")
    print(df_resultados)
    print(f"\nTabela salva em: {caminho_csv}")

    melhor = df_resultados.sort_values(
        by=["f1_teste", "acuracia_teste", "loss_teste", "tempo_segundos"],
        ascending=[False, False, True, True]
    ).iloc[0]

    caminho_melhor = os.path.join(PASTA_RESULTADOS, "questao6_melhor_modelo.csv")
    melhor.to_frame().T.to_csv(caminho_melhor, index=False)

    print("\nMelhor modelo da Questão 6:")
    print(melhor)
    print(f"\nMelhor modelo salvo em: {caminho_melhor}")

    gerar_grafico_loss_q6(curvas_train_loss, curvas_test_loss)
    gerar_grafico_acuracia_q6(curvas_train_acc, curvas_test_acc)


def gerar_grafico_loss_q6(curvas_train_loss, curvas_test_loss):
    plt.figure(figsize=(10, 6))

    for modelo in curvas_train_loss:
        plt.plot(curvas_train_loss[modelo], linestyle="-", label=f"{modelo} treino")
        plt.plot(curvas_test_loss[modelo], linestyle="--", label=f"{modelo} teste")

    plt.title("Questão 6 - Curvas de loss das quatro melhores configurações")
    plt.xlabel("Épocas")
    plt.ylabel("Loss")
    plt.xticks(range(0, 51, 5))
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao6_curvas_loss_modelos.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")


def gerar_grafico_acuracia_q6(curvas_train_acc, curvas_test_acc):
    plt.figure(figsize=(10, 6))

    for modelo in curvas_train_acc:
        plt.plot(curvas_train_acc[modelo], linestyle="-", label=f"{modelo} treino")
        plt.plot(curvas_test_acc[modelo], linestyle="--", label=f"{modelo} teste")

    plt.title("Questão 6 - Curvas de acurácia das quatro melhores configurações")
    plt.xlabel("Épocas")
    plt.ylabel("Acurácia")
    plt.xticks(range(0, 51, 5))
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao6_curvas_acuracia_modelos.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")
import os
import ast
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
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


def carregar_melhor_modelo_q6():
    caminho = os.path.join(PASTA_RESULTADOS, "questao6_melhor_modelo.csv")

    if not os.path.exists(caminho):
        print("Arquivo questao6_melhor_modelo.csv não encontrado. Usando configuração padrão.")
        return (100,), 0.1, 0.9, None

    df = pd.read_csv(caminho)
    melhor = df.iloc[0]

    topologia = ast.literal_eval(melhor["topologia"])
    learning_rate = float(melhor["learning_rate"])
    momentum = float(melhor["momentum"])

    if "quantidade_atributos" in melhor:
        quantidade_atributos = int(melhor["quantidade_atributos"])
    else:
        quantidade_atributos = None

    return topologia, learning_rate, momentum, quantidade_atributos


def preparar_dados_fold(X_train_raw, X_test_raw, y_train, feature_names, quantidade_atributos):
    """
    Aplica seleção de atributos e padronização dentro de cada fold.

    Importante:
    - O SelectKBest é ajustado apenas no treino do fold.
    - O StandardScaler também é ajustado apenas no treino do fold.
    - O teste do fold recebe apenas transform, evitando vazamento de dados.
    """

    if quantidade_atributos is None or quantidade_atributos == len(feature_names):
        X_train_sel = X_train_raw.values
        X_test_sel = X_test_raw.values
        atributos_usados = feature_names
    else:
        seletor = SelectKBest(score_func=f_classif, k=quantidade_atributos)

        X_train_sel = seletor.fit_transform(X_train_raw, y_train)
        X_test_sel = seletor.transform(X_test_raw)

        indices = seletor.get_support(indices=True)
        atributos_usados = [feature_names[i] for i in indices]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_sel)
    X_test = scaler.transform(X_test_sel)

    return X_train, X_test, atributos_usados


def executar_questao7(dados):
    """
    Questão 7 - Validação cruzada k-fold.

    Usa o melhor modelo escolhido na Questão 6:
    - topologia;
    - learning rate;
    - momentum;
    - quantidade de atributos selecionados.
    """

    X = dados["X"]
    y = dados["y"]
    classes = dados["classes"]
    feature_names = dados["feature_names"]

    topologia, learning_rate, momentum, quantidade_atributos = carregar_melhor_modelo_q6()

    print("\nQuestão 7 - Modelo final usado na validação cruzada")
    print("Topologia:", topologia)
    print("Learning rate:", learning_rate)
    print("Momentum:", momentum)

    if quantidade_atributos is None:
        print("Quantidade de atributos: todos os atributos")
    else:
        print("Quantidade de atributos:", quantidade_atributos)

    k = 5
    epochs = 50

    skf = StratifiedKFold(
        n_splits=k,
        shuffle=True,
        random_state=42
    )

    resultados = []

    curvas_loss = {}
    curvas_acuracia = {}

    for fold, (train_index, test_index) in enumerate(skf.split(X, y), start=1):
        print(f"\nExecutando fold {fold}/{k}...")

        X_train_raw = X.iloc[train_index]
        X_test_raw = X.iloc[test_index]

        y_train = y[train_index]
        y_test = y[test_index]

        X_train, X_test, atributos_usados = preparar_dados_fold(
            X_train_raw,
            X_test_raw,
            y_train,
            feature_names,
            quantidade_atributos
        )

        print("Atributos usados no fold:", atributos_usados)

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

        fold_losses = []
        fold_accuracies = []

        inicio = time.time()

        for epoch in range(epochs):
            mlp.partial_fit(X_train, y_train, classes=classes)

            y_test_pred_epoch = mlp.predict(X_test)
            y_test_proba_epoch = mlp.predict_proba(X_test)

            loss_epoch = log_loss(y_test, y_test_proba_epoch, labels=classes)
            acc_epoch = accuracy_score(y_test, y_test_pred_epoch)

            fold_losses.append(loss_epoch)
            fold_accuracies.append(acc_epoch)

        tempo = time.time() - inicio

        y_pred = mlp.predict(X_test)
        y_proba = mlp.predict_proba(X_test)

        loss = log_loss(y_test, y_proba, labels=classes)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)

        resultados.append({
            "fold": fold,
            "topologia": str(topologia),
            "learning_rate": learning_rate,
            "momentum": momentum,
            "quantidade_atributos": len(atributos_usados),
            "atributos_usados": ", ".join(atributos_usados),
            "loss": loss,
            "acuracia": acc,
            "f1_score": f1,
            "precisao": precision,
            "revocacao": recall,
            "tempo_segundos": tempo,
            "epocas": epochs
        })

        curvas_loss[f"Fold {fold}"] = fold_losses
        curvas_acuracia[f"Fold {fold}"] = fold_accuracies

        print(f"Loss: {loss:.6f}")
        print(f"Acurácia: {acc:.6f}")
        print(f"F1-score: {f1:.6f}")
        print(f"Tempo: {tempo:.2f} segundos")

    salvar_resultados_questao7(resultados, curvas_loss, curvas_acuracia)


def salvar_resultados_questao7(resultados, curvas_loss, curvas_acuracia):
    df_resultados = pd.DataFrame(resultados)

    caminho_csv = os.path.join(PASTA_RESULTADOS, "questao7_resultados_folds.csv")
    df_resultados.to_csv(caminho_csv, index=False)

    resumo = pd.DataFrame({
        "metrica": ["loss", "acuracia", "f1_score", "precisao", "revocacao"],
        "media": [
            df_resultados["loss"].mean(),
            df_resultados["acuracia"].mean(),
            df_resultados["f1_score"].mean(),
            df_resultados["precisao"].mean(),
            df_resultados["revocacao"].mean()
        ],
        "desvio_padrao": [
            df_resultados["loss"].std(),
            df_resultados["acuracia"].std(),
            df_resultados["f1_score"].std(),
            df_resultados["precisao"].std(),
            df_resultados["revocacao"].std()
        ],
        "variancia": [
            df_resultados["loss"].var(),
            df_resultados["acuracia"].var(),
            df_resultados["f1_score"].var(),
            df_resultados["precisao"].var(),
            df_resultados["revocacao"].var()
        ]
    })

    caminho_resumo = os.path.join(PASTA_RESULTADOS, "questao7_resumo.csv")
    resumo.to_csv(caminho_resumo, index=False)

    print("\nResultados por fold:")
    print(df_resultados)
    print(f"\nResultados salvos em: {caminho_csv}")

    print("\nResumo da validação cruzada:")
    print(resumo)
    print(f"\nResumo salvo em: {caminho_resumo}")

    gerar_grafico_loss_q7(curvas_loss)
    gerar_grafico_acuracia_q7(curvas_acuracia)


def gerar_grafico_loss_q7(curvas_loss):
    plt.figure(figsize=(10, 6))

    for fold, curva in curvas_loss.items():
        plt.plot(curva, label=fold)

    plt.title("Questão 7 - Curvas de loss por fold")
    plt.xlabel("Épocas")
    plt.ylabel("Loss")
    plt.xticks(range(0, 51, 5))
    plt.legend()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao7_curvas_loss_folds.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")


def gerar_grafico_acuracia_q7(curvas_acuracia):
    plt.figure(figsize=(10, 6))

    for fold, curva in curvas_acuracia.items():
        plt.plot(curva, label=fold)

    plt.title("Questão 7 - Curvas de acurácia por fold")
    plt.xlabel("Épocas")
    plt.ylabel("Acurácia")
    plt.xticks(range(0, 51, 5))
    plt.legend()
    plt.grid(True, alpha=0.4)

    caminho = os.path.join(PASTA_GRAFICOS, "questao7_curvas_acuracia_folds.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Gráfico salvo em: {caminho}")
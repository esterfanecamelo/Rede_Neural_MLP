import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


CAMINHO_BASE = "dados/Dry_Bean_Dataset.xlsx"
PASTA_RESULTADOS = "resultados"
PASTA_GRAFICOS = "graficos"


def criar_pastas():
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    os.makedirs(PASTA_GRAFICOS, exist_ok=True)


def carregar_base():
    df = pd.read_excel(CAMINHO_BASE)

    print("Base carregada com sucesso!")
    print("Formato da base:", df.shape)
    print("\nDistribuição das classes:")
    print(df["Class"].value_counts())

    return df


def preparar_dados():
    """
    Prepara a base Dry Bean Dataset.

    Retorna:
    - treino
    - validação
    - teste
    - classes
    - nomes dos atributos

    """

    df = carregar_base()

    X = df.drop("Class", axis=1)
    y = df["Class"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("\nMapeamento das classes:")
    for codigo, classe in enumerate(label_encoder.classes_):
        print(f"{codigo} = {classe}")

    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X,
        y_encoded,
        test_size=0.30,
        random_state=42,
        stratify=y_encoded
    )

    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    print("\nTamanhos dos conjuntos:")
    print("Treino:", X_train.shape)
    print("Validação:", X_val.shape)
    print("Teste:", X_test.shape)

    return {
        "X": X,
        "y": y_encoded,
        "feature_names": list(X.columns),
        "label_encoder": label_encoder,
        "classes": np.unique(y_encoded),

        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,

        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,

        "X_train_raw": X_train_raw,
        "X_val_raw": X_val_raw,
        "X_test_raw": X_test_raw
    }
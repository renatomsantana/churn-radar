"""Modelos de churn: regressão logística como base e gradient boosting para comparar.

A avaliação separa 20% dos clientes como teste (estratificado pelo churn) e usa
validação cruzada estratificada de 5 dobras no treino para comparar os modelos.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.dados import baixar, ler_clientes, limpar

ALVO = "Churn"
NUMERICAS = ["tenure", "MonthlyCharges", "TotalCharges"]
SEMENTE = 42
METRICAS = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "brier": "neg_brier_score",
}


def separar_x_y(clientes: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return clientes.drop(columns=ALVO), clientes[ALVO].astype(int)


def colunas_categoricas(x: pd.DataFrame) -> list[str]:
    return [c for c in x.columns if c not in NUMERICAS]


def preprocessador(x: pd.DataFrame, escalar: bool) -> ColumnTransformer:
    numericas = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer(
        [
            ("num", numericas, NUMERICAS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                colunas_categoricas(x),
            ),
        ]
    )


def modelos(x: pd.DataFrame) -> dict[str, Pipeline]:
    return {
        "logistica": Pipeline(
            [
                ("prep", preprocessador(x, escalar=True)),
                ("modelo", LogisticRegression(max_iter=1000)),
            ]
        ),
        "boosting": Pipeline(
            [
                ("prep", preprocessador(x, escalar=False)),
                (
                    "modelo",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05, max_iter=200, max_depth=3, random_state=SEMENTE
                    ),
                ),
            ]
        ),
    }


def dividir(clientes: pd.DataFrame, fracao_teste: float = 0.2):
    x, y = separar_x_y(clientes)
    return train_test_split(x, y, test_size=fracao_teste, stratify=y, random_state=SEMENTE)


def comparar_cv(x: pd.DataFrame, y: pd.Series, dobras: int = 5) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=dobras, shuffle=True, random_state=SEMENTE)
    linhas = []
    for nome, pipeline in modelos(x).items():
        notas = cross_validate(pipeline, x, y, cv=cv, scoring=METRICAS)
        linha = {"modelo": nome}
        for metrica in METRICAS:
            valores = notas[f"test_{metrica}"]
            if metrica == "brier":
                valores = -valores
            linha[f"{metrica}_media"] = valores.mean()
            linha[f"{metrica}_dp"] = valores.std()
        linhas.append(linha)
    return pd.DataFrame(linhas).set_index("modelo")


def avaliar(y: pd.Series, probabilidade: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": roc_auc_score(y, probabilidade),
        "pr_auc": average_precision_score(y, probabilidade),
        "brier": brier_score_loss(y, probabilidade),
    }


if __name__ == "__main__":
    clientes = limpar(ler_clientes(baixar()))
    x_treino, x_teste, y_treino, y_teste = dividir(clientes)

    print(f"Treino: {len(x_treino)} clientes, teste: {len(x_teste)}")
    print(f"Taxa de churn no teste: {y_teste.mean():.1%}\n")
    print("Validação cruzada (5 dobras, treino):")
    print(comparar_cv(x_treino, y_treino).round(3).to_string())

    print("\nConjunto de teste:")
    for nome, pipeline in modelos(x_treino).items():
        pipeline.fit(x_treino, y_treino)
        notas = avaliar(y_teste, pipeline.predict_proba(x_teste)[:, 1])
        print(nome, {k: round(v, 3) for k, v in notas.items()})

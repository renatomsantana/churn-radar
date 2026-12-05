import numpy as np
import pandas as pd
import pytest

from src.modelo import NUMERICAS, avaliar, colunas_categoricas, dividir, modelos, separar_x_y


def clientes_sinteticos(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    contrato = rng.choice(["Month-to-month", "One year", "Two year"], size=n)
    tenure = rng.integers(0, 72, size=n)
    mensal = rng.uniform(20, 110, size=n)
    churn = (contrato == "Month-to-month") & (tenure < 24)
    return pd.DataFrame(
        {
            "Contract": contrato,
            "PaperlessBilling": rng.choice([True, False], size=n),
            "tenure": tenure,
            "MonthlyCharges": mensal,
            "TotalCharges": mensal * tenure,
            "Churn": churn,
        },
        index=[f"c{i}" for i in range(n)],
    )


def test_separar_x_y_tira_o_alvo_e_converte_para_inteiro():
    x, y = separar_x_y(clientes_sinteticos())
    assert "Churn" not in x.columns
    assert set(y.unique()) <= {0, 1}


def test_colunas_categoricas_excluem_as_numericas():
    x, _ = separar_x_y(clientes_sinteticos())
    assert colunas_categoricas(x) == ["Contract", "PaperlessBilling"]
    assert not set(colunas_categoricas(x)) & set(NUMERICAS)


def test_dividir_mantem_a_proporcao_de_churn():
    clientes = clientes_sinteticos(400)
    _, _, y_treino, y_teste = dividir(clientes)
    assert len(y_teste) == 80
    assert y_treino.mean() == pytest.approx(y_teste.mean(), abs=0.02)


@pytest.mark.parametrize("nome", ["logistica", "boosting"])
def test_modelos_aprendem_o_padrao_e_aceitam_categoria_nova(nome):
    x, y = separar_x_y(clientes_sinteticos())
    pipeline = modelos(x)[nome].fit(x, y)

    novo = x.head(1).assign(Contract="Three year")
    assert pipeline.predict_proba(novo).shape == (1, 2)
    assert avaliar(y, pipeline.predict_proba(x)[:, 1])["roc_auc"] > 0.9


def test_avaliar_com_previsao_perfeita():
    y = pd.Series([0, 1, 0, 1])
    notas = avaliar(y, np.array([0.0, 1.0, 0.0, 1.0]))
    assert notas == {"roc_auc": 1.0, "pr_auc": 1.0, "brier": 0.0}

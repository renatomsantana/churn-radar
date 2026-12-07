import numpy as np
import pandas as pd
import pytest

from src.negocio import LIMIARES
from src.prever import carregar, pontuar, salvar, treinar


def clientes_sinteticos(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    contrato = rng.choice(["Month-to-month", "One year", "Two year"], size=n)
    tenure = rng.integers(0, 72, size=n)
    mensal = rng.uniform(20, 110, size=n)
    return pd.DataFrame(
        {
            "Contract": contrato,
            "tenure": tenure,
            "MonthlyCharges": mensal,
            "TotalCharges": mensal * tenure,
            "Churn": (contrato == "Month-to-month") & (tenure < 24),
        },
        index=[f"c{i}" for i in range(n)],
    )


@pytest.fixture(scope="module")
def artefato():
    return treinar(clientes_sinteticos())


def test_treinar_escolhe_um_limiar_da_grade(artefato):
    assert artefato["limiar"] in LIMIARES
    assert artefato["premissas"]["taxa_sucesso"] == 0.3


def test_pontuar_ignora_o_alvo_e_marca_quem_passa_do_limiar(artefato):
    clientes = clientes_sinteticos(20)
    resultado = pontuar(artefato, clientes)
    assert resultado.index.equals(clientes.index)
    assert resultado["abordar"].equals(resultado["probabilidade"] >= artefato["limiar"])
    sem_alvo = pontuar(artefato, clientes.drop(columns="Churn"))
    pd.testing.assert_frame_equal(resultado, sem_alvo)


def test_modelo_salvo_e_carregado_pontua_igual(artefato, tmp_path):
    caminho = salvar(artefato, tmp_path / "modelos" / "churn.joblib")
    clientes = clientes_sinteticos(20)
    pd.testing.assert_frame_equal(
        pontuar(carregar(caminho), clientes), pontuar(artefato, clientes)
    )


def test_avisa_quando_a_versao_do_sklearn_muda(artefato, tmp_path):
    caminho = salvar({**artefato, "versao_sklearn": "0.0.0"}, tmp_path / "antigo.joblib")
    with pytest.warns(UserWarning, match="0.0.0"):
        carregar(caminho)

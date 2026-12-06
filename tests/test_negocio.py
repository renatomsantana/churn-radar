import numpy as np
import pytest

from src.negocio import Premissas, curva_lucro, ganho_se_abordado, lucro_no_limiar, melhor_limiar

PREMISSAS = Premissas(
    custo_contato=10.0, desconto=0.0, meses_desconto=0, taxa_sucesso=0.5, horizonte_meses=10
)


def test_ganho_de_quem_cancelaria_e_de_quem_ficaria():
    y = np.array([1, 0])
    mensal = np.array([100.0, 100.0])
    assert ganho_se_abordado(y, mensal, PREMISSAS).tolist() == [490.0, -10.0]


def test_desconto_entra_no_custo_de_todo_abordado():
    premissas = Premissas(
        custo_contato=0.0, desconto=0.2, meses_desconto=3, taxa_sucesso=0.0, horizonte_meses=12
    )
    assert ganho_se_abordado(np.array([1]), np.array([50.0]), premissas)[0] == pytest.approx(-30.0)


def test_curva_conta_abordados_e_soma_o_lucro():
    y = np.array([1, 1, 0, 0])
    prob = np.array([0.9, 0.6, 0.4, 0.1])
    mensal = np.full(4, 100.0)
    curva = curva_lucro(y, prob, mensal, PREMISSAS, limiares=np.array([0.5, 0.3, 0.05]))

    assert curva["abordados"].tolist() == [2, 3, 4]
    assert curva["churn_abordados"].tolist() == [2, 2, 2]
    assert curva["lucro"].tolist() == [980.0, 970.0, 960.0]
    assert melhor_limiar(curva) == 0.5


def test_limiar_acima_de_tudo_nao_aborda_ninguem():
    y = np.array([1, 0])
    assert lucro_no_limiar(y, np.array([0.2, 0.1]), np.array([50.0, 50.0]), PREMISSAS, 0.95) == 0.0


def test_melhor_limiar_cai_quando_a_oferta_funciona_mais():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=500)
    prob = np.clip(0.3 * y + rng.uniform(0, 0.7, size=500), 0, 1)
    mensal = rng.uniform(20, 110, size=500)

    fraca = Premissas(taxa_sucesso=0.1)
    forte = Premissas(taxa_sucesso=0.5)
    assert melhor_limiar(curva_lucro(y, prob, mensal, forte)) < melhor_limiar(
        curva_lucro(y, prob, mensal, fraca)
    )

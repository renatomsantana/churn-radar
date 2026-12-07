import pandas as pd
import pytest

from src.dados import limpar


def base(**sobrescrever):
    dados = {
        "customerID": ["a", "b", "c"],
        "SeniorCitizen": [0, 1, 0],
        "Partner": ["Yes", "No", "No"],
        "Dependents": ["No", "No", "Yes"],
        "PhoneService": ["Yes", "Yes", "No"],
        "PaperlessBilling": ["No", "Yes", "Yes"],
        "Churn": ["No", "Yes", "No"],
        "tenure": [12, 0, 3],
        "TotalCharges": ["840.5", " ", "90"],
    }
    dados.update(sobrescrever)
    return pd.DataFrame(dados)


def test_limpar_converte_sim_nao_e_indexa_por_cliente():
    resultado = limpar(base())
    assert resultado.index.tolist() == ["a", "b", "c"]
    assert resultado["Churn"].tolist() == [False, True, False]
    assert resultado["SeniorCitizen"].tolist() == [False, True, False]


def test_total_em_branco_no_primeiro_mes_vira_zero():
    assert limpar(base())["TotalCharges"].tolist() == [840.5, 0.0, 90.0]


def test_total_em_branco_com_tempo_de_casa_e_erro():
    with pytest.raises(ValueError, match="TotalCharges"):
        limpar(base(TotalCharges=["840.5", " ", " "]))


def test_valor_inesperado_em_coluna_sim_nao_e_erro():
    with pytest.raises(ValueError, match="Churn"):
        limpar(base(Churn=["No", "Talvez", "No"]))


def test_limpar_aceita_base_sem_churn():
    resultado = limpar(base().drop(columns="Churn"))
    assert "Churn" not in resultado.columns
    assert resultado["Partner"].tolist() == [True, False, False]


def test_sem_outra_coluna_sim_nao_e_erro():
    with pytest.raises(KeyError):
        limpar(base().drop(columns="Partner"))

"""Escolha do limiar de decisão pelo resultado financeiro de uma campanha de retenção.

Cada cliente acima do limiar recebe uma oferta. As premissas de custo e de sucesso são
hipóteses de exemplo (a base não traz esses valores) e ficam todas em `Premissas`:

- abordar um cliente custa `custo_contato` mais um desconto de `desconto` sobre a
  mensalidade durante `meses_desconto` meses;
- um cliente que ia cancelar e recebe a oferta fica com probabilidade `taxa_sucesso`;
- um cliente retido preserva `horizonte_meses` meses de mensalidade.

O limiar é escolhido com probabilidades fora da dobra (validação cruzada no treino) e
só depois aplicado ao teste, para não escolher o limiar olhando a resposta.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.dados import baixar, ler_clientes, limpar
from src.modelo import SEMENTE, dividir, modelos

LIMIARES = np.round(np.arange(0.05, 0.951, 0.01), 2)


@dataclass(frozen=True)
class Premissas:
    custo_contato: float = 5.0
    desconto: float = 0.20
    meses_desconto: int = 3
    taxa_sucesso: float = 0.30
    horizonte_meses: int = 12


def ganho_se_abordado(y: np.ndarray, mensal: np.ndarray, premissas: Premissas) -> np.ndarray:
    """Valor esperado de abordar cada cliente, dado se ele de fato cancelaria."""
    custo = premissas.custo_contato + premissas.desconto * mensal * premissas.meses_desconto
    receita_salva = premissas.taxa_sucesso * mensal * premissas.horizonte_meses
    return np.where(y == 1, receita_salva, 0.0) - custo


def curva_lucro(
    y: np.ndarray,
    probabilidade: np.ndarray,
    mensal: np.ndarray,
    premissas: Premissas,
    limiares: np.ndarray = LIMIARES,
) -> pd.DataFrame:
    y = np.asarray(y)
    probabilidade = np.asarray(probabilidade)
    ganho = ganho_se_abordado(y, np.asarray(mensal, dtype=float), premissas)
    linhas = []
    for limiar in limiares:
        abordados = probabilidade >= limiar
        linhas.append(
            {
                "limiar": limiar,
                "abordados": int(abordados.sum()),
                "churn_abordados": int((abordados & (y == 1)).sum()),
                "lucro": float(ganho[abordados].sum()),
            }
        )
    return pd.DataFrame(linhas)


def melhor_limiar(curva: pd.DataFrame) -> float:
    return float(curva.loc[curva["lucro"].idxmax(), "limiar"])


def lucro_no_limiar(y, probabilidade, mensal, premissas: Premissas, limiar: float) -> float:
    curva = curva_lucro(y, probabilidade, mensal, premissas, limiares=np.array([limiar]))
    return float(curva["lucro"].iloc[0])


def probabilidade_fora_da_dobra(pipeline, x: pd.DataFrame, y: pd.Series) -> np.ndarray:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    return cross_val_predict(pipeline, x, y, cv=cv, method="predict_proba")[:, 1]


def _moeda(valor: float) -> str:
    return f"US$ {valor:>10,.0f}".replace(",", ".")


if __name__ == "__main__":
    clientes = limpar(ler_clientes(baixar()))
    x_treino, x_teste, y_treino, y_teste = dividir(clientes)
    mensal_treino = x_treino["MonthlyCharges"].to_numpy()
    mensal_teste = x_teste["MonthlyCharges"].to_numpy()
    premissas = Premissas()
    print(f"Premissas: {premissas}\n")

    print(f"Teste: {len(y_teste)} clientes, {int(y_teste.sum())} cancelaram")
    todos = ganho_se_abordado(y_teste.to_numpy(), mensal_teste, premissas).sum()
    print(f"  abordar todos:     {_moeda(todos)}")
    print(f"  abordar ninguém:   {_moeda(0)}\n")

    oof, prob_teste = {}, {}
    for nome, pipeline in modelos(x_treino).items():
        oof[nome] = probabilidade_fora_da_dobra(pipeline, x_treino, y_treino)
        curva = curva_lucro(y_treino, oof[nome], mensal_treino, premissas)
        limiar = melhor_limiar(curva)

        prob_teste[nome] = pipeline.fit(x_treino, y_treino).predict_proba(x_teste)[:, 1]
        no_teste = curva_lucro(
            y_teste, prob_teste[nome], mensal_teste, premissas, limiares=np.array([0.5, limiar])
        )
        print(f"{nome}: limiar escolhido no treino = {limiar:.2f}")
        for linha in no_teste.itertuples():
            print(
                f"  limiar {linha.limiar:.2f}: aborda {linha.abordados:>4}, "
                f"pega {linha.churn_abordados:>3} churns, lucro {_moeda(linha.lucro)}"
            )
        print()

    print("Sensibilidade à taxa de sucesso da oferta (logística):")
    for taxa in [0.1, 0.2, 0.3, 0.5]:
        variante = replace(premissas, taxa_sucesso=taxa)
        limiar = melhor_limiar(curva_lucro(y_treino, oof["logistica"], mensal_treino, variante))
        lucro = lucro_no_limiar(y_teste, prob_teste["logistica"], mensal_teste, variante, limiar)
        todos = ganho_se_abordado(y_teste.to_numpy(), mensal_teste, variante).sum()
        print(
            f"  sucesso {taxa:.0%}: limiar {limiar:.2f}, lucro no teste {_moeda(lucro)} "
            f"(abordar todos: {_moeda(todos)})"
        )

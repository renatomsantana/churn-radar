"""Treina o modelo final, salva em disco e pontua clientes novos.

O modelo final é a regressão logística treinada com todos os clientes. O limiar de
decisão sai do lucro da campanha (premissas padrão de `src.negocio`) calculado com
probabilidades fora da dobra na base inteira.

Uso:
    python -m src.prever treinar
    python -m src.prever pontuar exemplos/clientes_novos.csv
"""

import argparse
import warnings
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from src.dados import baixar, ler_clientes, limpar
from src.modelo import ALVO, modelos, separar_x_y
from src.negocio import Premissas, curva_lucro, melhor_limiar, probabilidade_fora_da_dobra

CAMINHO_MODELO = Path("models/churn_logistica.joblib")


def treinar(clientes: pd.DataFrame, premissas: Premissas = Premissas()) -> dict:
    x, y = separar_x_y(clientes)
    pipeline = modelos(x)["logistica"]
    fora_da_dobra = probabilidade_fora_da_dobra(pipeline, x, y)
    curva = curva_lucro(y, fora_da_dobra, x["MonthlyCharges"], premissas)
    return {
        "pipeline": pipeline.fit(x, y),
        "limiar": melhor_limiar(curva),
        "premissas": asdict(premissas),
        "versao_sklearn": sklearn.__version__,
    }


def salvar(artefato: dict, caminho: Path = CAMINHO_MODELO) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefato, caminho)
    return caminho


def carregar(caminho: Path = CAMINHO_MODELO) -> dict:
    artefato = joblib.load(caminho)
    if artefato["versao_sklearn"] != sklearn.__version__:
        warnings.warn(
            f"modelo salvo com scikit-learn {artefato['versao_sklearn']}, "
            f"rodando com {sklearn.__version__}; treine de novo se der erro"
        )
    return artefato


def pontuar(artefato: dict, clientes: pd.DataFrame) -> pd.DataFrame:
    x = clientes.drop(columns=ALVO, errors="ignore")
    probabilidade = artefato["pipeline"].predict_proba(x)[:, 1]
    return pd.DataFrame(
        {"probabilidade": probabilidade, "abordar": probabilidade >= artefato["limiar"]},
        index=x.index,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    comandos = parser.add_subparsers(dest="comando", required=True)
    comandos.add_parser("treinar", help="treina com a base inteira e salva o modelo")
    p_pontuar = comandos.add_parser("pontuar", help="pontua um CSV no formato da base")
    p_pontuar.add_argument("arquivo", type=Path)
    p_pontuar.add_argument("--saida", type=Path, help="grava o resultado em CSV")
    args = parser.parse_args(argv)

    if args.comando == "treinar":
        clientes = limpar(ler_clientes(baixar()))
        artefato = treinar(clientes)
        caminho = salvar(artefato)
        limiar = artefato["limiar"]
        print(f"Modelo salvo em {caminho} ({len(clientes)} clientes, limiar {limiar:.2f})")
        return

    resultado = pontuar(carregar(), limpar(ler_clientes(args.arquivo)))
    if args.saida:
        resultado.to_csv(args.saida)
    print(resultado.round(3).to_string())


if __name__ == "__main__":
    main()

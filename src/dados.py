"""Leitura e limpeza da base Telco Customer Churn (IBM).

Fonte: https://github.com/IBM/telco-customer-churn-on-icp4d (data/Telco-Customer-Churn.csv),
dados fictícios de uma operadora publicados pela IBM como exemplo.
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
CAMINHO_PADRAO = Path("data/raw/Telco-Customer-Churn.csv")

COLUNAS_SIM_NAO = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]


def baixar(caminho: Path = CAMINHO_PADRAO) -> Path:
    if not caminho.exists():
        caminho.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, caminho)
    return caminho


def ler_clientes(caminho: Path = CAMINHO_PADRAO) -> pd.DataFrame:
    return pd.read_csv(caminho)


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """Indexa por cliente e converte Sim/Não e valores para tipos numéricos.

    Churn é opcional, para limpar também clientes novos que ainda não têm resposta.
    TotalCharges vem em branco para quem está no primeiro mês (tenure 0):
    ainda não houve cobrança, então vira 0.
    """
    out = df.set_index("customerID")
    for coluna in [c for c in COLUNAS_SIM_NAO if c != "Churn" or c in out.columns]:
        valores = out[coluna].map({"Yes": True, "No": False})
        if valores.isna().any():
            raise ValueError(f"{coluna} tem valor fora de Yes/No")
        out[coluna] = valores.astype(bool)
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(bool)

    total = pd.to_numeric(out["TotalCharges"].str.strip(), errors="coerce")
    sem_cobranca = total.isna() & out["tenure"].eq(0)
    if (total.isna() & ~sem_cobranca).any():
        raise ValueError("TotalCharges ausente para cliente com tenure > 0")
    out["TotalCharges"] = total.fillna(0.0)
    return out


if __name__ == "__main__":
    caminho = baixar()
    clientes = limpar(ler_clientes(caminho))
    print(f"{len(clientes)} clientes, taxa de churn {clientes['Churn'].mean():.1%}")

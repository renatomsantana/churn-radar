# churn-clientes

Previsão de cancelamento (churn) de clientes de uma operadora de telecom, com foco em
métricas de negócio e não só em acurácia. Projeto em andamento.

## Dados

Base Telco Customer Churn, publicada pela IBM como dado de exemplo (clientes fictícios):
https://github.com/IBM/telco-customer-churn-on-icp4d

São 7.043 clientes e 21 colunas (serviços contratados, tipo de contrato, forma de pagamento,
valores cobrados e se o cliente cancelou). 26,5% cancelaram. O arquivo bruto não fica no Git.

## Como rodar

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.dados
python -m pytest
```

`python -m src.dados` baixa o CSV para `data/raw/` e mostra o total de clientes e a taxa de churn.

## Cadernos

- `notebooks/01_exploracao.ipynb`: quem cancela. Contrato mês a mês, poucos meses de casa, fibra ótica,
  boleto eletrônico e falta de suporte técnico concentram o churn; o efeito do contrato se mantém
  dentro de cada faixa de tempo de casa.

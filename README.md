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

## Modelagem

`python -m src.modelo` separa 20% dos clientes como teste (1.409, estratificado pelo churn) e compara
dois modelos por validação cruzada de 5 dobras no treino (5.634 clientes):

| Modelo | ROC AUC (CV) | PR AUC (CV) | Brier (CV) | ROC AUC (teste) | PR AUC (teste) | Brier (teste) |
|---|---|---|---|---|---|---|
| Regressão logística | 0,846 ± 0,013 | 0,661 ± 0,019 | 0,135 | 0,842 | 0,634 | 0,138 |
| HistGradientBoosting | 0,848 ± 0,011 | 0,668 ± 0,021 | 0,134 | 0,844 | 0,661 | 0,135 |

A diferença entre os dois fica dentro do desvio padrão da validação cruzada. O boosting tem PR AUC
um pouco maior no teste, mas a regressão logística chega perto e é mais fácil de explicar. A escolha
do limiar de decisão fica para a etapa de métricas de negócio, que pesa o custo de reter um cliente
contra o custo de perdê-lo.

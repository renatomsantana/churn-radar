# churn-radar

Previsão de cancelamento (churn) de clientes de uma operadora de telecom, com foco em
métricas de negócio e não só em acurácia: o limiar de decisão sai do lucro de uma campanha de retenção.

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

## Métricas de negócio

`python -m src.negocio` simula uma campanha de retenção: quem passa do limiar recebe uma oferta. As
premissas são hipóteses de exemplo, porque a base não traz custos nem resultado de campanhas:

- abordar um cliente custa US$ 5 mais 20% de desconto na mensalidade por 3 meses;
- 30% dos clientes que iam cancelar ficam depois da oferta;
- cada cliente retido preserva 12 meses de mensalidade.

O limiar é escolhido no treino, com probabilidades fora da dobra (validação cruzada de 5 dobras), e
só então aplicado ao teste (1.409 clientes, 374 cancelaram). Valores em dólar, como na base:

| Estratégia | Abordados | Churns abordados | Lucro no teste |
|---|---|---|---|
| Ninguém | 0 | 0 | US$ 0 |
| Todos | 1.409 | 374 | US$ 36.748 |
| Logística, limiar 0,50 | 318 | 209 | US$ 42.454 |
| Logística, limiar 0,17 (escolhido) | 747 | 336 | US$ 52.576 |
| Boosting, limiar 0,50 | 294 | 197 | US$ 39.356 |
| Boosting, limiar 0,21 (escolhido) | 650 | 316 | US$ 52.371 |

Com essas premissas, perder um cliente custa bem mais que abordar um que ficaria, então o limiar
ótimo fica muito abaixo de 0,5. Os dois modelos empatam em lucro; a logística segue como escolha
pela simplicidade.

O resultado depende muito da taxa de sucesso da oferta, que é o número mais incerto:

| Sucesso da oferta | Limiar escolhido | Lucro no teste (logística) | Abordar todos |
|---|---|---|---|
| 10% | 0,56 | US$ 2.994 | US$ -28.568 |
| 20% | 0,28 | US$ 24.948 | US$ 4.090 |
| 30% | 0,17 | US$ 52.576 | US$ 36.748 |
| 50% | 0,13 | US$ 112.693 | US$ 102.064 |

Quanto pior a oferta funciona, mais seletiva a campanha precisa ser, e é aí que o modelo vale mais:
com 10% de sucesso, abordar todo mundo dá prejuízo e o modelo ainda tira lucro.

## Usar o modelo

`python -m src.prever treinar` treina a regressão logística com os 7.043 clientes e salva o modelo em
`models/` (fora do Git), junto com o limiar de lucro calculado com probabilidades fora da dobra na
base inteira. Com as premissas acima, o limiar sai 0,16.

`python -m src.prever pontuar arquivo.csv` lê um CSV com as mesmas colunas da base (Churn é opcional)
e devolve a probabilidade de cancelamento e se o cliente entra na campanha. Use `--saida` para gravar
o resultado. Com os quatro clientes fictícios de `exemplos/clientes_novos.csv`:

```
python -m src.prever pontuar exemplos/clientes_novos.csv
            probabilidade  abordar
customerID
novo-1              0.780     True
novo-2              0.027    False
novo-3              0.759     True
novo-4              0.002    False
```

Os dois abordados têm contrato mês a mês, fibra ótica e poucos meses de casa; os outros dois têm
contrato anual ou de dois anos.

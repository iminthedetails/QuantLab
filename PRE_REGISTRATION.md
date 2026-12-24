# Pré-registro operacional do EXP-001 · F03.5

**Estado bloqueado para execução.** Este registro antecede qualquer backtest histórico desta etapa. Implementação validada em `b571180ae146c4393e7a902afc74f4432d05ed7f`. Foram aprovados 119 testes, Ruff, Ruff format --check e mypy. O [protocolo](QUANT_F00_v1.0/RESEARCH_PROTOCOL.md) prevalece. O [adendo](ADENDO_F03.2B.md) restaura o IC bilateral. Não há aprovação de estratégia.

## Identidade dos insumos

SHA-256 dos arquivos de texto versionados abaixo após normalizar CRLF para LF. Para os CSVs, hash dos bytes locais, conferido contra o [manifesto](binance-vision-manifest.json). Ele identifica também cada um dos 178 ZIPs. O [registro F01](DATA_MANIFEST.md) descreve cobertura, validações e restrições de uso pessoal.

| Insumo | SHA-256 |
|---|---|
| binance-vision-manifest.json | `d15c74e067f346437cce1defc4772b8a3f4d16dedab96324cc4c6225ae04556c` |
| requirements-dev.txt | `86999c11f657d7cdd8edf9b28cb5b5dc997e9de6bb8a9d7ab4ee032be5a0ef7c` |
| BTCUSDT normalizado | `72fe9395898b18a799a51aae6ec960aaa92a2a929a04dd016c672dcaf00cbdaf` |
| ETHUSDT normalizado | `a9cd0addf155deb0b7c37be079fc1844bee013bb4c7e92d3373bf502aab480a3` |

Antes de executar, verificar commit, dependências e hashes. Registrar divergências e interromper. Os CSVs terminam em 2024-12-31. O histórico anterior ao bloco fornece apenas aquecimento.

## Evidência sintética anterior

O relatório local e os checkpoints originais permanecem fora do Git. A execução pertence exclusivamente a `8a4f8cb74858cf94965b401515d039a65baac42f`, com Python 3.13.17, NumPy 2.5.5, VectorBT 1.2.2 e dois processos. Não retomar com o código novo. Hashes SHA-256 dos bytes originais e identificadores do manifesto, sem normalização.

| Campo | Valor |
|---|---|
| run_id | `579ed20cf57707510070c3b8088a22b6946dc4d3171737d21f4adf4bca4db889` |
| source_sha256 | `5302b1b5b759862422f32b1ca583a33d4b19180088d5e3b7de56d311e1464149` |
| dataset_sha256 | `2b471f32c678d6df0dbb5df3bd7b3da4ad8fa03e8015e71df1c58add6a52ecaf` |
| settings_sha256 | `7d0e7ba524f320231cefb6d308b653fd4fc7b8b52fcd200bddff3e2d8ee9e064` |
| data/validacao-sintetica.json | `6c75b9da0f4038cd01e3715c555c43fb8d4ce3554f009c738f183737d6ce946c` |
| data/validacao-sintetica.json.checkpoints/manifest.json | `47c7cdb934c7dc316781ab5540070ccc07c8fbc0322302331ba86119f65c5acc` |

Conferidos antes da edição o hash das fontes locais, a identidade comum, os checksums, índices e casos dos 104 checkpoints. O relatório indica 944,16 s, zero falhas registradas e cinco reconciliações por família. Recálculo adicional em Decimal das dez operações a partir de saldos anteriores, alvos e aberturas registrados passou nas tolerâncias das fixtures. Não houve nova simulação integral ou revisão humana independente nesta etapa. O bootstrap era reservado ao HR e não produziu esses resultados.

Nulo com seed 20261213, PCG64 e Cholesky, 100 trajetórias conjuntas, 161 fechamentos de aquecimento e 1.802 dias avaliados. Covariância e média de log-retornos conforme [gerador](src/quantlab/synthetic.py) e seção 6. Quatro casos adicionais de alta, baixa, reversão e choques. Comparar com e sem custos. Investigar anomalias sem exigir perda em cada trajetória.

## Taxas e condições observadas na F03.5

A [tabela Spot brasileira](https://www.binance.com/pt-BR/fee/trading) mostra para Usuário Regular (VIP 0) maker e taker de 0,100% cada, ou 0,075% com desconto BNB. Nenhum dos dois pares consta na [lista pública consultada de promoções de taxa zero](https://www.binance.com/pt-BR/fee/tradingPromote). O [programa taker](https://www.binance.com/en/square/post/385273100069235) prevê reembolso condicionado a participação no volume e elegibilidade para pares USDT/USDC entre 09/11/2026 e 03/01/2027 UTC. Descontos e reembolsos ficam fora do modelo. A [comissão individual](https://github.com/binance/binance-spot-api-docs/blob/master/faqs/commission_faq.md) exige consulta autenticada, fora do escopo.

Metadados públicos exchangeInfo consultados sem candles. Ambos em TRADING, Spot permitido, MARKET disponível, tick de 0,01 USDT e NOTIONAL mínimo de 5 USDT aplicável a mercado com média de cinco minutos. [Definições dos filtros](https://github.com/binance/binance-spot-api-docs/blob/master/filters.md).

| Par | serverTime informado (ms) | LOT_SIZE mínimo e passo | Máximo MARKET_LOT_SIZE |
|---|---:|---:|---:|
| [BTCUSDT](https://data-api.binance.vision/api/v3/exchangeInfo?symbol=BTCUSDT) | 1798144543624 | 0,00001 BTC | 245,19569037 BTC |
| [ETHUSDT](https://data-api.binance.vision/api/v3/exchangeInfo?symbol=ETHUSDT) | 1798144544549 | 0,0001 ETH | 5303,77052250 ETH |

Os tempos retornados pela API são posteriores à data de referência da sessão (13/12/2026). A consulta comprova a resposta observada, sem certificar vigência naquela data ou reconstruir filtros históricos. As tarifas públicas tampouco demonstram o custo efetivo de cada ordem.

## Execução e precisão

- Spot 1D UTC, BTCUSDT e ETHUSDT long-only. Cada bloco inicia com 10.000 USDT em caixa sem rendimento, 5.000 por sleeve independente das candidatas. Sem alavancagem. O fechamento confirmado t decide, a abertura t+1 dimensiona o alvo aprovado via VectorBT 1.2.2, from_order_func e TargetPercent. Sensibilidade t+2 mantém a decisão original em fila, sem recalcular a banda.
- Base por lado de 10 bps sobre o notional executado mais 5 bps de slippage adverso no preço. Estresse de 20 mais 10 bps. Sem duplicar spread. Reportar valor marcado e liquidação final com custos separadamente. Sem fila, impacto, tributação ou garantia de execução na abertura.
- Preço e quantidade float64 fracionários. Sem arredondar a tick ou lote, impor mínimo ou reconstruir rejeições por filtros. Aplicar os filtros atuais ao passado introduziria informação posterior. A aproximação admite ordens inviáveis e resíduos negociáveis apenas no simulador.
- [Motor](src/quantlab/execution.py) com cancelamento numérico do VectorBT em 1e-12 absoluto e 1e-9 relativo. Contra zero só se aplica o absoluto. Rejeitar patrimônio até 1e-12, valores não finitos e saldos negativos. Banda em Decimal sem tolerância. Nos [testes independentes](tests/test_vectorbt_accounting.py), erro máximo entre piso absoluto e 1e-12 vezes o módulo da referência. Piso de 1e-9 para valores monetários e 1e-12 para unidades e pesos. Na CLI anterior, allclose com atol e rtol de 1e-9 e lado exato. Preservar essa distinção. O baseline suprime diferenças até quatro epsilons de float64 vezes o valor-alvo.
- Episódio por ativo da primeira posição positiva após zero até retorno a zero. Incluir fluxos e custos de entrada e saída. Rebalancear não divide o episódio. Reentrada abre outro. Marcar os abertos no último fechamento e reportá-los separadamente. Maior lucro dividido pela soma dos positivos em cada grupo, NA sem positivos.

## Grade, decisão e inferência

IS efetivo de 25/01/2018 a 31/12/2022. VAL de 01/01/2023 a 31/12/2024. Exigir 160 retornos completos comuns. Em cada família percorrer L de 30, 50, 75, 110 e 160 dias nessa ordem. H1 negocia mudanças do indicador de retorno de L dias estritamente positivo, com peso 1 ou 0. H2 aplica o mesmo filtro e, por L, alvos de 20% e 40% nessa ordem, divididos pelo desvio amostral de 30 retornos simples anualizado por √365, com teto 1. Após aquecimento, sinal inválido ou volatilidade inválida ou nula na H2 implica saída. Banda H2 inclusiva de 0,05 sobre peso efetivo ao fechamento, saída integral incondicional. Total de 15 variantes.

Comparar por ativo e cesto com caixa, buy-and-hold, 50/50 estático, 50/50 trimestral e exposições trimestrais de 25%, 50% e 75%. Escolher a passiva mais próxima da exposição média no VAL, menor peso em empate. Comparação por volatilidade realizada no HR limitada a 100%, ex post, registrar diferença residual.

Selecionar no VAL uma candidata íntegra e coberta por família pelo maior Sharpe líquido do cesto, depois menor turnover e ordem da grade. Métricas indefinidas ficam NA. Sem evidência para ordenar, declarar inconclusivo. Reportar métricas da seção 5 e DSR diário em IS+VAL e VAL com N bruto, 15 e efetivo. Para o HR, bootstrap circular pareado em fluxo próprio PCG64, seed 20261213, 2.000 réplicas por bloco de 20, 40 e 60 dias, IC bilateral percentil de 95% conforme [adendo](ADENDO_F03.2B.md).

Exigir no HR retorno positivo e Sharpe superior ao hold e à passiva comparável em base e estresse, MDD menor que hold em base e estabilidade nos L imediatamente adjacentes com mesmo alvo, retorno base não negativo e diferença de Sharpe estritamente positiva contra a passiva comparável. Sinalizar bordas. Reportar atraso, sensibilidade à volatilidade, regimes e concentração. Meta de redução relativa de MDD de 30%, DSR e IC são diagnósticos. Aplicar os quatro estados da seção 7 sem substituir a selecionada.

## Ledger e custódia

Antes da primeira consulta experimental, abrir `trials.csv` UTF-8 em modo de acréscimo com um escritor. Uma linha por evento. Registrar início antes de executar e resultado ou falha em nova linha ligada por parent_id. Incluir tentativas manuais, abandonos e correções sem apagar linhas. Identificadores únicos, UTC ISO 8601, parâmetros e métricas em JSON com aspas CSV, NA explícito. Guardar hashes dos artefatos e versões do ledger para detectar alterações. Isso não garante imutabilidade.

```csv
event_id,parent_id,timestamp_utc,experiment,hypothesis,parameters_json,asset_or_basket,block,dataset_sha256,commit,engine,engine_version,config_sha256,seed,costs_bps,delay,metrics_json,status,error,artifact_sha256
```

HR retrospectivo de 01/01/2025 a 30/11/2026 reservado a custodiante humano ou processo isolado. Manter arquivos, manifesto e trilha de acessos fora do alcance do código e dos agentes de calibração. Registrar responsável, instante UTC, finalidade e hashes por acesso. A F01.1 registrou apenas nomes no índice público. Esta etapa não consultou o HR. **Lacre não comprovado.** Sem evidência de custódia, tratar como não lacrado. Antes de abrir, congelar também seleção VAL, vizinhos, benchmarks, configurações e hashes. Um único lote autorizado, sem recalibração. Qualquer exposição indevida exige registro de contaminação e revisão.

## Evidência científica e limites

- [Bailey e López de Prado, 2014](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf). O DSR considera seleção múltipla e não normalidade. N efetivo interpolado é uma sensibilidade dependente das correlações. Não corrige sozinho a dependência serial.
- [Ledoit e Wolf, 2008, manuscrito UZH](https://www.econ.uzh.ch/apps/workingpapers/wp/iewwp320.pdf). Os autores propõem bootstrap studentizado. O IC percentil do protocolo é distinto e a cobertura nominal não foi demonstrada para estes retornos.
- [Moskowitz, Ooi e Pedersen, 2012](https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum). Evidência em futuros e forwards não valida diretamente tendência diária long-only em cripto Spot.
- [Moreira e Muir, 2017, versão NBER](https://www.nber.org/papers/w22208). Gestão de risco em carteiras de fatores não valida o alvo diário limitado e a banda da H2.

## Pendências de liberação

A seção 9 está documentada quanto ao modelo, ao ambiente e às fontes públicas. Não há comprovação de comissão individual histórica, filtros históricos ou sincronização da data da API. Não foi apresentado parecer integral da Neon High no repositório para conferir eventuais ressalvas adicionais. A conferência automatizada não substitui a revisão manual das dez operações prevista na seção 6. Exigir essa revisão e registrar a situação da custódia antes de liberar. A regra de regimes da seção 7 permanece uma proposta diagnóstica. Não houve abertura de ledger experimental, execução de EXP-001 ou autorização de uso de capital real.

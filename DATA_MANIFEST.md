# Manifesto de dados

## Ingestão F01.3

Execute na raiz do projeto com a `.venv` de Python 3.13 configurada na F01.2.

```powershell
.\.venv\Scripts\python.exe src/quantlab/ingest.py
```

A ingestão cobre os arquivos mensais Spot 1D de BTCUSDT e ETHUSDT de agosto de 2017 a dezembro de 2024. O comando valida o SHA-256 publicado antes de armazenar cada ZIP em `data/binance-vision/raw/` e reutiliza o arquivo local quando seu hash continua válido. Os CSVs consolidados em `normalized/` usam timestamps ISO 8601 UTC e preservam o campo que a Binance designa como ignorado. Lacunas, duplicatas ou candles inválidos interrompem a publicação do manifesto.

A F01.3 validou 178 ZIPs e 2.694 candles por par, de 2017-08-17 a 2024-12-31, sem lacunas, duplicatas ou violações de esquema e OHLCV. Os SHA-256 dos ZIPs e CSVs foram conferidos. O 160º retorno comum usa o fechamento do candle de 2018-01-24, conhecido na virada UTC. A abertura de **2018-01-25 UTC** é o primeiro início comum elegível do IS.

O [manifesto versionado](binance-vision-manifest.json) é uma cópia do manifesto local da F01.3. Registra URLs, datas UTC, hashes, contagens, esquema e versão do parser. Os caminhos do JSON são relativos a `data/binance-vision/`, diretório ignorado pelo Git. Desde a F02.4B, a validação de ambos os símbolos precede a publicação dos CSVs e o manifesto local é substituído por último.

## Verificação preliminar F01.1

Verificações realizadas em 13 de dezembro de 2026 para klines Spot de 1 dia UTC de BTCUSDT e ETHUSDT.

## Cobertura e amostra

- Consultei a listagem pública do bucket S3 apontado pelo [índice Binance Vision](https://data.binance.vision/), com `list-type=2` e o prefixo `data/spot/monthly/klines/{símbolo}/1d/`. A resposta de cada par veio sem truncamento e listou 112 ZIPs, de 2017-08 a 2026-11. Os 107 meses de 2018-01 a 2026-11 têm ZIP e arquivo `.CHECKSUM` listados para ambos os pares. No holdout, a consulta se limitou aos nomes dos objetos no índice.
- Verifiquei em memória apenas os ZIPs de agosto de 2017 e seus arquivos `.CHECKSUM`. Cada ZIP continha um CSV sem cabeçalho com 15 linhas de 12 campos, aberturas consecutivas à meia-noite UTC entre 2017-08-17 e 2017-08-31 e fechamentos um milissegundo antes da meia-noite seguinte. Ambos os hashes coincidiram com os publicados.

| Par | ZIP consultado | SHA-256 |
| --- | --- | --- |
| BTCUSDT | [2017-08](https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2017-08.zip) | `c92970f74893163b848f117a37fa5e7110ee1d800c0d9ada949940fccccfdd2f` |
| ETHUSDT | [2017-08](https://data.binance.vision/data/spot/monthly/klines/ETHUSDT/1d/ETHUSDT-1d-2017-08.zip) | `cdde9e90a40ce640cd5383b46d7ff5593c1b850248cba79def82b3e98607e8f6` |

## Formato, licença e taxas

- Esquema documentado em ordem de coluna. Abertura (timestamp), preço de abertura, máxima, mínima, fechamento, volume do ativo-base, fechamento (timestamp), volume do ativo de cotação, número de negócios, volume taker de compra no ativo-base, volume taker de compra no ativo de cotação e campo ignorado. A amostra pré-2025 usa milissegundos. A Binance documenta microssegundos para Spot a partir de 2025-01-01. A API documenta UTC como fuso padrão dos klines. O provedor pode substituir arquivos históricos e publica hashes das revisões. [Binance Public Data](https://github.com/binance/binance-public-data) · [Documentação da API Spot](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market)
- Os termos específicos do dataset indicam CC BY-NC-SA 4.0, salvo indicação específica, e incluem pesquisa algorítmica retrospectiva para uso pessoal não comercial. Vedam exploração comercial do dataset e uso para execução proprietária ao vivo. Derivações redistribuídas exigem atribuição ao Binance Vision e manutenção da licença. A indicação MIT aparece no README do repositório. [Termos do Binance Vision](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md) · [Licença CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- A tabela Spot do Brasil publica 0,100% maker e 0,100% taker para Usuário Regular, ou 0,075% para ambos com pagamento em BNB. A taxa taker padrão equivale a 10 bps por lado. A Binance também anunciou reembolso temporário de taker para usuários e pares USDT/USDC elegíveis, condicionado a volume e disponibilidade regional. A taxa efetiva por par, conta e período segue pendente. [Tabela Spot](https://www.binance.com/pt-BR/fee/trading) · [Promoções Spot](https://www.binance.com/pt-BR/fee/tradingPromote) · [Comunicado do programa taker](https://www.binance.com/en/square/post/385273100069235)

## Referências do protocolo

- Bailey e López de Prado (2014) ajustam o Sharpe para seleção entre tentativas e não normalidade. A dependência entre variantes exige avaliar a sensibilidade ao número efetivo de tentativas. [Artigo](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)
- Ledoit e Wolf (2008) propõem um intervalo bootstrap studentizado para a diferença de Sharpe com dependência temporal. O procedimento circular do protocolo requer validação própria. [Artigo](https://www.ledoit.net/Robust_Sharpe_2008.pdf)
- Moskowitz, Ooi e Pedersen (2012) estudam momentum em futuros líquidos com horizontes mensais. A transferência para cripto Spot diário long-only é hipótese. [Artigo](https://doi.org/10.1016/j.jfineco.2011.11.003)
- Moreira e Muir (2017) escalam carteiras mensais pelo inverso da variância realizada. A H2 usa alvo de volatilidade, limite de peso e banda diária. [Artigo](https://doi.org/10.1111/jofi.12513)

## Pendências

- O manifesto de conteúdo do holdout e o registro de acessos ficam com o custodiante ou processo isolado, conforme o protocolo.
- A F03.5 confirmou a tabela pública de Usuário Regular e consultou os filtros Spot de BTCUSDT e ETHUSDT. O [pré-registro](PRE_REGISTRATION.md) discrimina condições promocionais, divergência temporal da API, aproximação fracionária e limitações quanto às comissões individuais e aos lotes históricos. As fixtures independentes da F02.1 à F02.4A validaram a contabilidade, banda, atraso e liquidação no VectorBT 1.2.2.

## Ambiente histórico da F01.1

Windows x64, CPython 3.15.2, Git 2.56.1.windows.1 e pip 26.2.2. A F01.2 migrou para CPython 3.13 e atualizou `requirements-dev.txt` com versões e hashes dos wheels dessa plataforma, incluindo VectorBT. [pytest no PyPI](https://pypi.org/project/pytest/9.2.0/) · [Ruff no PyPI](https://pypi.org/project/ruff/0.17.7/) · [mypy no PyPI](https://pypi.org/project/mypy/2.4.1/)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy
```

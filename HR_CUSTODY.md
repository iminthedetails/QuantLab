# EXP-001 · Plano e custódia do HR retrospectivo

**F03.7B. Custódia independente ausente e lacre não comprovado.** A conta atual opera a coleta e a abertura. O diretório próprio separa os arquivos do HR da árvore de calibração. A mesma conta pode acessar ambos. O HR é retrospectivo e público. O histórico conhecido da F01.1 inclui listagem de nomes de arquivo.

## Plano anterior à abertura

O commit da F03.7B vincula [plano legível por máquina](HR_PLAN.json), executor, parser, pré-registro corrigido, adendos, dependências e protocolo. Fixar o hash completo desse commit em registro externo antes da coleta. A referência IS/VAL é o executor aa8e794. O plano registra hashes dos bytes do ledger e dos três relatórios na conclusão do lote, o ID do evento final, as medianas do IS e as passivas do VAL por ativo e cesto. A correção de “estritamente positiva” aplica a seção 7 do protocolo.

| Papel | Configuração | Passiva do cesto | BTC | ETH |
|---|---|---:|---:|---:|
| Selecionada | H1_50 | 75% | 75% | 75% |
| Vizinhas | H1_30 | 50% | 75% | 50% |
| | H1_75 | 75% | 75% | 75% |
| Selecionada | H2_50_0.2 | 25% | 25% | 25% |
| Vizinhas | H2_30_0.2 e H2_75_0.2 | 25% | 25% | 25% |
| Sensibilidade | H2_50_0.4 | 50% | 50% | 50% |

- Janela UTC de 01/01/2025 a 30/11/2026, 699 dias. Conferir 46 ZIPs Spot mensais, checksums oficiais, esquema, OHLCV, abertura à meia-noite e fechamento no último microssegundo do dia. Exigir continuidade dos dois ativos. Aplicar somente os 161 últimos fechamentos anteriores ao HR para aquecimento após validar os CSVs de origem. Iniciar em caixa com 10.000 USDT e sleeves independentes de 5.000 nas candidatas.
- Lote fixo de 29 avaliações. Caixa, hold estático, 50/50 trimestral, passivas trimestrais de 25%, 50% e 75%, e as duas selecionadas em base (10+5 bps, t+1), estresse (20+10 bps, t+1) e atraso (10+5 bps, t+2). Vizinhas e sensibilidade somente em base. Marcação final e liquidação hipotética com os custos de cada cenário. [Convenções contábeis](PRE_REGISTRATION.md)
- Decisão econômica exclusivamente no cesto das selecionadas. Em base e estresse exigir retorno líquido > 0 e Sharpe acima do hold e da passiva específica. Exigir MDD base inferior ao hold. Cada vizinha precisa de retorno base ≥ 0 e diferença de Sharpe > 0 contra sua própria passiva. As duas selecionadas têm vizinhos de ambos os lados. Falha econômica implica rejeição. Se faltar uma métrica decisiva e nenhuma falha for conhecida, registrar inconclusão. Falha de integridade invalida o lote. Elegibilidade limita-se a paper trading e exige também os portões mecânicos do protocolo. Ficam vedadas substituição por vizinhas e recalibração.
- Comparações pareadas de Sharpe do cesto contra hold e passiva correspondente em cada cenário. PCG64 reiniciado por comparação, seed 20261213, 2.000 réplicas por bloco circular de 20, 40 e 60 dias com índices comuns. IC bilateral de 95% por percentis lineares. Intervalos indefinidos são inconclusivos. Reportar separadamente a evidência inferencial. Limite inferior positivo, DSR prévio, redução relativa de MDD de 30%, atraso e concentração têm uso diagnóstico.
- O vol-matched ex post usa como referência a carteira integral trimestral do mesmo escopo e cenário. Calcular a razão de volatilidades diárias amostrais, limitar a 100% e reaplicar a carteira trimestral com custos. Relatar teto, exposição realizada e diferença anualizada residual. Com referência degenerada, registrar inconclusão. A exposição ex post é não investível. Classificar os ativos com os limiares fixos do IS conforme [adendo de regimes](ADENDO_OPERACIONAL_F03.6B.md). Separar concentração em episódios encerrados e abertos.

## Responsabilidades e autorização

O responsável pelo projeto registra a revisão manual das operações, o estado dos portões mecânicos, a autorização, o commit e a situação da custódia. Guardar o SHA-256 impresso na coleta com esse registro e preservar a trilha de acessos, incluindo falhas e exposições anteriores. A autorização cobre uma abertura única. Após a criação da trava de abertura, preservar os arquivos e registrar eventual falha para revisão. A proibição de repetir o lote ou recalibrar permanece aplicável.

## PowerShell no ambiente atual

Usar a raiz do projeto, a conta atual e a venv existente. O executor confere o commit, o plano, as versões instaladas e os hashes dos CSVs de aquecimento de IS/VAL. A coleta cria o diretório QuantLab-EXP-001-HR no perfil do usuário, fora do projeto, e verifica os arquivos compactados por SHA-256.

```powershell
$env:PYTHONPATH = 'src'
$commit = Read-Host 'Hash completo autorizado da F03.7B'
.\.venv\Scripts\python.exe -m quantlab.hr collect --commit $commit
if ($LASTEXITCODE -ne 0) { throw 'Coleta interrompida' }
```

Guardar o SHA-256 impresso e usar a mesma conta e o mesmo commit para a abertura. O comando de abertura usa somente arquivos locais.

```powershell
$env:PYTHONPATH = 'src'
$commit = Read-Host 'Hash completo autorizado da F03.7B'
$digest = Read-Host 'SHA-256 registrado na coleta'
.\.venv\Scripts\python.exe -m quantlab.hr open --commit $commit --manifest-sha256 $digest
if ($LASTEXITCODE -ne 0) { throw 'Interromper e preservar evidências para revisão' }
```

Os arquivos collection.lock e opening.lock têm criação exclusiva e persistente. A trava de abertura é criada após verificar identidade e manifesto, antes de interpretar os ZIPs, e consome a abertura mesmo em caso de interrupção. A trilha access.jsonl registra operações, horário UTC, operador, commit e hashes. Os arquivos brutos, manifestos, CSVs e relatórios ficam no diretório segregado. Conferir o evento COMPLETE e seus hashes antes de usar os resultados.

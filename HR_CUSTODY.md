# EXP-001 · Plano e custódia do HR retrospectivo

**Preparação F03.7. Lacre não comprovado.** O HR é retrospectivo e público. O histórico conhecido da F01.1 inclui listagem de nomes de arquivo. A pessoa responsável pela custódia registra a situação real do isolamento, inclusive exposições anteriores. Uma ACL local e um hash permitem verificar controles e alterações. O proprietário ainda pode copiar ou remover arquivos. A unicidade global depende de um único custodiante e da preservação externa da trilha.

## Plano anterior à abertura

O commit da F03.7 vincula [plano legível por máquina](HR_PLAN.json), executor, parser, pré-registro corrigido, adendos, dependências e protocolo. Fixar o hash completo desse commit em registro externo antes da coleta. A referência IS/VAL é o executor aa8e794. O plano registra hashes dos bytes do ledger e dos três relatórios na conclusão do lote, o ID do evento final, as medianas do IS e as passivas do VAL por ativo e cesto. A correção de “estritamente positiva” aplica a seção 7 do protocolo.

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

O responsável pelo projeto deve registrar antes da coleta o custodiante designado, conta e máquina dedicadas, revisão manual das operações, estado dos portões mecânicos, autorização e commit. O custodiante mantém arquivos, manifestos, hashes e log em ambiente Windows separado, fora do acesso dos agentes e da conta de calibração. Restringir o compartilhamento e a sincronização. Guardar em registro externo protegido a autorização, SID, data UTC, finalidade, hash do plano, hash bruto impresso pela coleta, hashes dos relatórios e cópia da trilha. Registrar também acessos manuais, falhas e exposições. Um incidente requer interrupção, preservação e revisão de contaminação. Abertura em outra cópia, remoção das travas ou repetição após falha violam o plano.

## PowerShell futuro na conta dedicada

Usar uma cópia Git local do projeto em checkout destacado do commit informado na entrega. Instalar CPython 3.13.17 x64 e preparar uma pasta de wheels conferidos. Disponibilizar somente os dois CSVs normalizados até 2024 previstos no manifesto, pelos caminhos relativos originais em data/binance-vision/normalized. A revisão de IS/VAL continua referenciada pelos hashes do plano. A árvore F03.7 é dedicada ao HR. A versão original de IS/VAL permanece no commit indicado no plano.

```powershell
$ErrorActionPreference = 'Stop'
$commit = Read-Host 'Hash completo autorizado da F03.7'
git switch --detach $commit
if ($LASTEXITCODE -ne 0) { throw 'Checkout inválido' }
py -3.13 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Falha na criação da venv' }
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .\wheels -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependências inválidas' }
$env:PYTHONPATH = 'src'
$vault = Join-Path $env:USERPROFILE 'QuantLab-EXP-001-HR'
$sid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
New-Item -ItemType Directory -Path $vault -ErrorAction Stop
icacls $vault /inheritance:r /grant:r "*${sid}:(OI)(CI)F" "*S-1-5-18:(OI)(CI)F"
if ($LASTEXITCODE -ne 0) { throw 'Falha na ACL' }
.\.venv\Scripts\python.exe -m quantlab.hr collect --commit $commit
if ($LASTEXITCODE -ne 0) { throw 'Coleta interrompida' }
```

A coleta baixa arquivos compactados e verifica SHA-256 sem descompactar. O custodiante arquiva o hash impresso fora do diretório local. Encerrar a conectividade da máquina antes da abertura. Confirmar no registro externo que o lote é único e está autorizado. A sessão seguinte parte da mesma raiz, com a mesma conta e checkout.

```powershell
$env:PYTHONPATH = 'src'
$commit = Read-Host 'Hash completo autorizado da F03.7'
$digest = Read-Host 'SHA-256 da coleta guardado pelo custodiante'
.\.venv\Scripts\python.exe -m quantlab.hr open --commit $commit --manifest-sha256 $digest
if ($LASTEXITCODE -ne 0) { throw 'Interromper e preservar evidências para revisão' }
```

O diretório privado exige proprietário igual ao SID da conta, herança desativada e permissões de acesso restritas à conta e ao sistema. Os arquivos collection.lock e opening.lock têm criação exclusiva e persistente. A segunda trava é criada após verificar identidade e manifesto, antes de interpretar qualquer ZIP, e consome a abertura mesmo em caso de interrupção. A trilha local access.jsonl registra operações, horário UTC, conta, commit e hashes. O custodiante mantém raw.json, normalized.json, originais, CSVs, metrics.csv, regimes.csv e report.json nessa área. Conferir o evento COMPLETE e seus hashes antes de disponibilizar ao responsável somente o relatório autorizado.

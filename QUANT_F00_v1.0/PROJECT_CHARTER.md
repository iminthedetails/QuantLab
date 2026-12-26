# Plataforma pessoal de inteligência financeira quantitativa

Versão 1.0 | 2026-12-13 | Fase 00 — metodologia congelada (registro histórico original; veja `docs/METHODOLOGY.md` em inglês)

## 1. Missão e não objetivos
Apoiar decisões de investimento e acumulação patrimonial de longo prazo com pesquisa reproduzível, comparação de carteiras e simulação. Descobrir vantagens econômicas é hipótese, não promessa. A ferramenta deve continuar útil mesmo quando estratégias ativas fracassarem. Renda adicional imediata é iniciativa separada. Licenciamento futuro é opcional e condicionado a demanda, direitos e segurança; não é critério de sobrevivência.

## 2. Escopo e restrições aprovadas
- Começar com BTC/USDT e ETH/USDT spot, long-only, sem alavancagem, capital exclusivamente virtual. Nenhuma credencial de negociação ou ordem real.
- Frequência diária no primeiro experimento; expansão somente por justificativa mensurável. Preservar interfaces para outras classes de ativos sem implementá-las antecipadamente.
- Reutilizar motores existentes; VectorBT aberto é o candidato primário para EXP-001, condicionado a testes de pesos-alvo e contabilidade. Freqtrade será avaliado em F05 apenas se representar fielmente a estratégia discreta sobrevivente. Não escrever motor próprio sem lacuna demonstrada.
- Execução local, sem novas assinaturas ou APIs pagas. Orçamento incremental inicial de R$ 0 (não inclui eletricidade, hardware existente ou tempo). Marco inicial de até 16 horas de trabalho, incluindo revisão de viabilidade; não é prazo de validação científica nem obrigação de encerrar o projeto.
- Sem dashboard, HFT, derivativos, agentes autônomos recorrentes ou execução ao vivo no MVP.

## 3. Responsabilidades e governança
O autor do projeto define arquitetura, metodologia, implementação, testes, orçamento, mudanças de escopo e qualquer futura exposição real, mantendo separação clara entre especificação metodológica, implementação verificada por testes automatizados e revisão crítica independente de premissas e alterações materiais nos marcos. Divergências técnicas são registradas e resolvidas por fontes primárias, testes ou declaração explícita de incerteza. Toda regra persistente permanece contestável por impacto material demonstrável.

## 4. Evolução por portões, não por calendário
| Fase | Entrega e condição de saída |
|---|---|
| F00 | Charter e protocolo auditados; decisões pendentes resolvidas e pré-registro congelado. |
| F01 | Dados versionados, checksums, UTC, lacunas e duplicatas verificadas; licença e origem documentadas. |
| F02 | Motor existente validado com casos conhecidos, reconciliação e testes de causalidade. |
| F03 | Experimento inicial H1/H2 com baselines, custos e registro integral de tentativas. |
| F04 | Validação independente, regimes, cenários sintéticos e limites do simulador documentados. |
| F05 | Paper trading prospectivo; reconciliação, falhas, recuperação e comparação de carteiras. |
| F06 | Evolução adaptativa se houver benefício incremental; expansão de ativos ou produto somente com justificativa. |

O marco de 16h avalia esforço, bloqueios e utilidade do próximo incremento. Pode resultar em continuar, reduzir escopo, pausar ou encerrar; a rejeição de uma estratégia não implica rejeição da infraestrutura. Nenhum resultado em 16h autoriza capital real.

## 5. Adaptação e arquitetura futura
Separar ingestão, estratégias, simulação, validação, risco e relatórios. Regras de regime e dimensionamento devem usar somente informações disponíveis na decisão. Estado desconhecido, dados inválidos ou deterioração material podem suspender novas posições simuladas. Testar a política adaptativa completa, incluindo seleção e troca de estratégias, contra baseline fixo; contabilizar turnover, atrasos e custos de transição. Exigir histerese e permanência mínima pré-registradas para evitar trocas por desempenho recente; controles de risco podem interromper a permanência. Champion–Challenger inicialmente em carteiras virtuais isoladas; promoção apenas por critérios pré-registrados e evidência prospectiva. Mudanças de parâmetros geram nova versão e nova hipótese. Ferramentas automatizadas podem propor pesquisas, não alterar limites nem executar ordens. Aprendizado online irrestrito fica fora do escopo.

## 6. Cenários e limites
Históricos: altas, baixas, lateralidade, crashes e mudanças de correlação. Sintéticos: tendências, saltos, volatilidade agrupada, ausência de vantagem e choques de liquidez. Execução: taxas, spread/slippage, atraso, ordens parciais, rejeições e capacidade. Dados/operação: lacunas, duplicatas, atraso, mudança de esquema, relógio, desconexão, reinício e reconciliação. OHLCV diário não revela trajetória intrabar, livro de ofertas ou prioridade de fila; tais cenários exigem dados e simulador adequados em fases posteriores. Nenhuma simulação cobre todos os futuros possíveis.

## 7. Governança, segurança e comercialização
Registrar hipóteses, dados, versões, código, configuração, custos, seeds, variantes, resultados negativos e decisões. Manter dados reservados isolados e trilha de acesso. Separar desempenho bruto, líquido de custos e eventual efeito tributário; não confundir USDT com caixa livre de risco. Não executar código de terceiros sem revisão; fixar dependências e respeitar licenças. Avaliar segurança, direitos de redistribuição e enquadramento regulatório antes de comercializar. Capital real exige etapa própria de aprovação humana, orçamento de perdas, avaliação de risco e evidência prospectiva suficiente; não há prazo automático de autorização.

## 8. Documentação e escopo de evidências
Até F03, documentação obrigatória limitada a este Charter, RESEARCH_PROTOCOL.md, manifesto de dados e trials.csv; configurações, testes e relatório do experimento são evidências operacionais obrigatórias. Outros documentos apenas quando houver necessidade concreta. As fontes acadêmicas e a documentação de dependências devem ser verificadas antes da execução; este arquivo não representa implementação nem certificação científica.

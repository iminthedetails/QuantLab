# Adendo operacional F03.6B · Regimes diagnósticos

Complementa o pré-registro e a seção 7 do protocolo. A convenção foi fixada antes da observação de resultados históricos desta etapa.

- Para o retorno do dia D, classificar cada ativo separadamente usando fechamentos até D−1. A tendência é de alta se o fechamento D−1 exceder D−91. Igualdade e queda são baixa.
- Usar desvio padrão amostral dos 30 retornos simples até D−1, anualizado por √365. No IS, a mediana por ativo acumula as volatilidades conhecidas antes dos dias do IS, incluindo a disponível antes de D. Preços anteriores ao IS aquecem as janelas. Acima da mediana é volatilidade alta. Igualdade e valores inferiores são baixa.
- Congelar para VAL e HR a mediana das volatilidades disponíveis antes de cada dia do IS. As janelas de tendência e volatilidade continuam móveis. O executor atual cobre IS e VAL.
- Janelas incompletas, fechamento inválido ou limiar indisponível produzem regime indisponível, com contagem separada.
- Para cada ativo, bloco, configuração, benchmark e cenário, reportar contagem, retorno líquido diário médio, volatilidade diária amostral, Sharpe e Sortino diários condicionais. Amostra insuficiente e denominador nulo geram NA. O grupo indisponível recebe apenas contagem. CAGR, drawdown, turnover e episódios permanecem associados ao bloco contínuo. Dias descontínuos de um regime entram como observações, sem recomposição de trajetória.
- Os regimes servem apenas ao diagnóstico. A seleção usa as métricas do bloco VAL completo.

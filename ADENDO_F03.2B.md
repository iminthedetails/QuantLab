# Convenções estatísticas da F03.2B

Adendo sujeito à auditoria. O protocolo congelado permanece como referência.

- Desvio padrão amostral com `ddof=1`, inclusive na dispersão dos Sharpes entre tentativas.
- DSR na frequência original dos retornos, com assimetria de Fisher–Pearson corrigida e curtose de Pearson corrigida. Exige pelo menos quatro observações. Reportar N bruto, DSR com N=15 e DSR com N efetivo pela interpolação de Bailey e López de Prado, em IS+VAL e VAL. A interpolação fica indefinida quando a correlação média é materialmente negativa. [Artigo, equação 2 e apêndice A.3](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)
- Bootstrap circular pareado com 2.000 réplicas por bloco de 20, 40 e 60 dias e seed 20261213. Na F03.5, o IC bilateral de 95% da seção 5 substitui o limite unilateral anterior. Para Sharpe da candidata menos Sharpe do benchmark, usar os percentis 2,5 e 97,5 com interpolação linear, mesmos índices diários para os dois retornos e anualização por √365. Um único fluxo PCG64 percorre os blocos na ordem indicada por comparação. Se a série couber em um bloco, o Sharpe original for indefinido ou faltar qualquer réplica válida, ambos os limites ficam NA. O limite inferior positivo é diagnóstico.
- Concentração é o maior lucro líquido por episódio dividido pela soma dos lucros líquidos positivos do grupo. Aplicar separadamente a episódios fechados e abertos. Sem episódios lucrativos, registrar NA.

# quantum-shopfloor

[English version](README.en.md)

**A IA prevê. O quântico ainda não decide, e eu medi por quê.**

[![Abrir no Colab: previsão](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Graca-Gerson/quantum-shopfloor/blob/main/notebooks/01_lead_time_forecast.ipynb) previsão do lead time ·
[![Abrir no Colab: QAOA](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Graca-Gerson/quantum-shopfloor/blob/main/notebooks/02_quantum_optimization.ipynb) QUBO, Ising e QAOA

Uma fábrica fictícia, dados sintéticos e uma pergunta real de planejamento: **quais ordens em aberto devem receber as poucas horas de reforço de hoje, para que os atrasos custem o mínimo possível?** A IA clássica prevê o lead time e o risco de atraso; um algoritmo quântico (QAOA) tenta escolher onde pôr o reforço. A resposta é honesta: a previsão funciona, e o QAOA, no simulador ideal, no simulador com ruído e num computador quântico real da IBM, não decide melhor que o acaso neste tamanho. Todo critério de sucesso foi registrado antes do experimento que ele julga.

- **O que foi construído:** previsão do lead time com aprendizado de máquina clássico, a decisão do reforço escrita como QUBO e Hamiltoniano de Ising em 11 qubits, QAOA no simulador ideal, no simulador com ruído e no ibm_kingston real, e uma demo vertical.
- **O que foi medido:** a previsão reduz o erro de 1,63 dia para 1,01 dia. O QAOA não põe mais probabilidade no melhor plano do que um sorteio uniforme, nas três camadas. Um guloso simples acha o melhor plano em 88,5 % das 200 carteiras, enquanto "prazo mais curto primeiro" erra em 85,5 %.
- **O que se aprendeu:** por que o QAOA falha aqui, medido: ele aprende a respeitar o limite de reforço, não a achar planos valiosos, e no hardware uma única camada já custa 194 CZ.

> **Fábrica fictícia.** A "Fábrica Exemplo", suas ordens, produtos e clientes são inventados. Nenhuma empresa real e nenhum dado real são usados neste repositório.

## A pergunta

Toda manhã, o planejador de produção tem uma carteira de ordens em aberto e um pouco de reforço: aqui, 16 h, em blocos de 2 h (8 blocos). Cada ordem precisa de alguns blocos para ganhar tempo. Pôr reforço numa ordem reduz o risco de ela atrasar, e cada nível de cliente tem o seu custo de atraso. O planejador precisa escolher as ordens que mais reduzem o custo esperado de atraso sem passar do reforço disponível.

## O pipeline

- **Dados.** 2.000 ordens geradas com semente fixa, com os efeitos que um planejador conhece: carga da fábrica (as filas crescem rápido acima de cerca de 70 %), atraso do fornecedor, número de operações e quantidade. O prazo é prometido a partir do lead time do cadastro do produto mais uma folga.
- **Previsão.** Regressão linear e gradient boosting preveem o lead time real na liberação, com divisão temporal e sem vazamento (o modelo só vê o que se sabia naquele momento). O risco de atraso vem dos resíduos empíricos.
- **Carteira do dia.** Carteiras de 7 ordens ainda em aberto na data do plano; o valor de cada ordem é quanto custo de atraso o reforço dela economiza.
- **QUBO e Ising.** A escolha vira uma mochila com penalidade quadrática e 4 bits de folga: 11 qubits. O Hamiltoniano de Ising é montado à mão e conferido por força bruta.
- **QAOA em três camadas.** Simulador ideal, simulador com ruído (FakeKingston, o modelo IBM Heron com os menores erros medianos) e o ibm_kingston real.
- **Demo.** Uma página Streamlit vertical, "Plano do dia", feita para o celular e para o vídeo.

Os motivos de cada parâmetro estão em [docs/parameters.md](docs/parameters.md), conferidos contra o código por um teste. Os critérios pré-registrados e o registro de mudanças estão em [docs/experiment_plan.md](docs/experiment_plan.md). Os documentos técnicos estão em inglês.

## Resultados

Cada número abaixo vem de `results/` e é conferido por um teste; o [docs/claims.md](docs/claims.md) classifica cada afirmação como resultado medido, hipótese da base simulada ou opinião.

### A IA prevê

No conjunto de teste, o erro absoluto médio da previsão é **1,01 dia, contra 1,63 dia do lead time do cadastro**. O modelo linear empata com o boosting (1,00 dia contra 1,01 dia): o ganho é contra o cadastro, não entre os dois modelos.

O cadastro tem acurácia balanceada de **0,50** na classe "atrasada" porque **nunca acusa atraso**: o prazo é o lead time do cadastro mais uma folga, então, por construção, ele sempre prevê "no prazo". A previsão chega a 0,77.

Ressalva: o autor escreveu a regra que gera estes dados. O modelo pode estar reaprendendo essa regra, e o acerto aqui não diz nada sobre uma fábrica real.

![Previsão contra o lead time do cadastro](figures/fig1_forecast_16x9.png)

### O quântico ainda não decide

Em palavras simples: em todas as camadas, o QAOA não pôs mais probabilidade no melhor plano do que um sorteio uniforme poria.

A métrica é a concentração de probabilidade: quanto da probabilidade medida cai na melhor alocação, P(ótimo), contra 0,781 % de um sorteio uniforme entre as alocações de 7 ordens. P(viável) é a probabilidade de uma alocação que cabe no reforço. Uma "carteira" é o conjunto de ordens em aberto de um dia. Os vereditos seguem os critérios registrados antes de cada execução.

| Camada | Carteiras | Mediana de P(ótimo) | Mediana de P(viável) | Decisão = ótimo | Veredito pré-registrado |
|---|---|---|---|---|---|
| Sorteio uniforme | 20 carteiras | 0,781 % | 0,59 | — | — |
| Simulador ideal, p = 1 | 20 carteiras | 0,783 % | 0,88 | 0 de 20 | sucesso parcial (indistinguível do acaso) |
| Simulador ideal, mesmas carteiras | 6 carteiras | 0,625 % | 0,902 | — | — |
| Simulador com ruído (FakeKingston) | 6 carteiras | 0,659 % | 0,882 | 0 de 6 | fracasso |
| **ibm_kingston, sem mitigação** | 6 carteiras | **0,525 %** | 0,886 | 0 de 6 | **fracasso** |
| ibm_kingston, desacoplamento dinâmico + twirling | 6 carteiras | 0,757 % | 0,839 | 0 de 6 | fracasso |

O hardware roda nas 6 carteiras da camada com ruído, não nas 20 carteiras da camada ideal. Nessas 6 carteiras, o sorteio uniforme tem P(viável) de 0,633, e o simulador ideal já fica abaixo do acaso (0,625 %): o "fracasso" do hardware é herdado da distribuição ideal. Numa distribuição tão perto da uniforme, a P(ótimo) não consegue mostrar quanto o ruído do hardware custa; a lição do hardware é a contagem de portas, logo abaixo.

**Execução real:** ibm_kingston, escolhido pela regra pré-registrada (menor erro CZ mediano do dia), em 2026-12-04, 4.096 shots por circuito, dois jobs: `dc9cm206hquc73a5pkvg` (sem mitigação) e `dc9cm3247qes73bjbvd0` (com desacoplamento dinâmico e twirling de Pauli). Os circuitos usam os ângulos achados no simulador ideal, como planejado; eles não foram otimizados de novo no hardware. Os dois jobs usaram 0,29 RU (cerca de 17 s de tempo quântico; RU é a unidade de cota da IBM), contra uma estimativa conservadora de 113,8 s. Contagens, circuitos e métricas estão em [results/hardware_run.json](results/hardware_run.json).

Três lições, todas medidas:

- **O QAOA aprende a regra, não a qualidade.** No simulador ideal, a P(viável) sobe bem acima do acaso (0,88 contra 0,59), enquanto a P(ótimo) fica no nível do acaso. Ele chega lá pedindo menos blocos de reforço (5,71 contra 7,75 do acaso), e a decisão dele nunca usa mais que 4 de 8 blocos. No hardware a P(viável) também é alta (0,886, ou 0,839 com twirling), mas não é evidência da mesma lição: erros de leitura e relaxação puxam os qubits medidos para o estado "não escolhida", isto é, para menos ordens com reforço, que cabem mais fácil. O twirling equilibra o viés de leitura, então 0,839 é o número mais conservador.
- **O custo no hardware.** A penalidade que impõe o limite de reforço liga todos os qubits entre si. Num chip em que cada qubit só conversa com os vizinhos, uma única camada do QAOA (p = 1) vira 194 CZ e profundidade de 300 a 306, como o simulador com ruído previu.
- **Um guloso simples ganha hoje.** "Valor por bloco de reforço" acerta o ótimo em 88,5 % das 200 carteiras (diferença média de 0,6 %), enquanto "prazo mais curto primeiro", a regra que o planejador costuma usar, erra em 85,5 % (diferença média de 29,5 %). Uma busca por força bruta resolve este tamanho na hora.

![QAOA contra uma escolha ao acaso](figures/fig2_qaoa_vs_random_16x9.png)

![Custo do circuito no hardware](figures/fig4_circuit_cost_16x9.png)

**Carteira da vitrine.** A demo e o vídeo usam a primeira carteira do lote em que "prazo mais curto primeiro" não acha o ótimo, critério escolhido antes de qualquer execução do QAOA. No hardware, a decisão nela parece boa (custo esperado de 4,83 contra 5,48 de um plano sorteado entre os que cabem), mas é um empate de contagens (87 contra 83) numa distribuição quase plana: exploratório, não ganho do QAOA. Amostrar o QAOA e ficar só com o que cabe perde para o sorteio entre os que cabem em 20 de 20 carteiras no simulador ideal.

**Transparência.** Um erro meu na busca dos ângulos foi encontrado por um teste de monotonicidade e corrigido; os dois resultados estão registrados (primeira execução: 0,75 % e 1 de 20). Uma análise secundária com o objetivo CVaR, decidida depois do resultado principal, ajuda pouco (0,93 % com p = 3) e precisa de 666 CZ; ela não foi ao hardware.

**Nenhuma vantagem quântica é afirmada.** Na opinião do autor, previsão já é terreno que a IA clássica cobre bem, e decisões combinatórias em escala são onde a computação quântica pode fazer diferença um dia.

**Próximo experimento (não executado):** penalização desbalanceada sem bits de folga, com 7 qubits em vez de 11 qubits e um circuito mais raso.

## Como executar

Você precisa do [Python 3.13](https://www.python.org/downloads/) e do [git](https://git-scm.com/downloads). Todos os comandos abaixo rodam num terminal, e a pasta de cada um está indicada antes dele. Nada aqui exige conta na IBM, exceto o último passo, que é opcional.

**Baixe o código** (de qualquer pasta):

```bash
git clone https://github.com/Graca-Gerson/quantum-shopfloor.git
cd quantum-shopfloor
```

Daqui em diante, todos os comandos rodam **na pasta `quantum-shopfloor`** que o `git clone` criou.

**Crie o ambiente e instale as dependências fixadas** (alguns minutos):

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

No Windows, crie o ambiente com `py -m venv .venv` depois de instalar o Python 3.13. O prompt passa a começar com `(.venv)`; mantenha este terminal aberto para os próximos passos.

**Rode os testes.** Espere uma linha terminando em `passed`, sem `failed`:

```bash
python -m pytest -q
```

**Abra os notebooks.** O `jupyter` não está nas dependências; o comando abaixo executa os dois notebooks e salva as saídas nos próprios arquivos (o `git status` vai mostrá-los como alterados). Eles também podem ser lidos no GitHub como estão, ou abertos no Colab pelos botões do topo; os valores que as saídas devem mostrar estão em [docs/colab_check.md](docs/colab_check.md).

```bash
python scripts/run_notebooks.py
```

**Abra a demo.** O Streamlit mostra um endereço local; abra no navegador e estreite a janela até a largura de um celular:

```bash
streamlit run app/streamlit_app.py
```

**Gere as figuras de novo** (gravadas em `figures/` e `docs/management/figures/`):

```bash
python scripts/make_figures.py
python -m src.management
python scripts/make_management_figures.py
```

**Ensaie o passo do hardware no seu computador** (sem conta): os mesmos circuitos, desacoplamento e twirling no simulador com ruído. O resultado vai para `results/hardware_rehearsal.json`.

```bash
python scripts/run_ibm.py --simulate
```

**Opcional: rode num hardware real da IBM.** Exige a **sua própria** conta IBM Quantum e consome a cota dela. As credenciais são lidas só das variáveis de ambiente `IBM_QUANTUM_TOKEN` e `IBM_QUANTUM_INSTANCE` (nomes no [.env.example](.env.example)); nunca as digite na linha de comando nem as versione. Este repositório já guarda a execução do autor em `results/hardware_jobs.json`, então uma execução nova precisa de `--overwrite-jobs` (sem ele, o script para antes de enviar qualquer coisa); depois, `git checkout results/` traz de volta os arquivos do autor. No bash ou no zsh (o padrão do macOS), leia as credenciais sem mostrar na tela e rode:

```bash
printf 'token: ' && read -rs IBM_QUANTUM_TOKEN && export IBM_QUANTUM_TOKEN && echo
printf 'instance: ' && read -rs IBM_QUANTUM_INSTANCE && export IBM_QUANTUM_INSTANCE && echo
python scripts/run_ibm.py --overwrite-jobs
```

No PowerShell, use `$env:IBM_QUANTUM_TOKEN = Read-Host "token" -MaskInput` e o mesmo para `IBM_QUANTUM_INSTANCE`.

O script escolhe a QPU pela regra pré-registrada, mostra uma estimativa do tempo quântico e espera você digitar `yes`. Cada ID de job é gravado assim que o job é enviado, então `python scripts/run_ibm.py --retrieve` busca o resultado depois.

## Como este projeto foi gerido

Projeto individual, planejado e acompanhado como uma pequena entrega, com revisão nas etapas críticas. Os documentos (em inglês) estão em [docs/management/](docs/management/) e saem de uma fonte única, o [tasks.csv](docs/management/tasks.csv), cuja consistência o CI confere:

- [Cronograma](docs/management/schedule.md): Gantt com linha de base, replanejamentos e status.
- [Matriz GUT](docs/management/gut_matrix.md) ([figura](docs/management/figures/gut_matrix.png)): riscos do projeto por gravidade, urgência e tendência.
- [Ishikawa](docs/management/ishikawa.md): causas de atraso das ordens, e quais o projeto modela.
- [Macroprocesso](docs/management/macro_process.md): o processo do projeto e o negócio AS IS / TO BE.
- [RACI](docs/management/raci.md): papéis em cada atividade.

Qualidade: critérios pré-registrados, testes rodados pelo CI no Ubuntu, no Windows e no macOS, testes de mutação da formulação (17 de 17 pegas), os portões de qualidade em [docs/quality_gates.md](docs/quality_gates.md) e o mapa de decisões e evidências em [docs/traceability.md](docs/traceability.md).


## Créditos

Desenvolvido com apoio de assistentes de IA; problema, decisões e revisão do autor.

Aprendizado do curso de Inteligência Artificial da FIAP e do Qiskit Fall Fest 2026 (imersão na FIAP).

Autor: Gerson Ferreira da Graca · [GitHub](https://github.com/Graca-Gerson) · [LinkedIn](https://www.linkedin.com/in/gerson-ferreira-da-graca-a0b603150)

Licença: [MIT](LICENSE).

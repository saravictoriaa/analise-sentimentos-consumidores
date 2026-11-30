# Análise de Sentimentos e Satisfação dos Consumidores

**Desenvolvimento de uma rede neural baseada em Transformers para classificação de avaliações de consumidores.**

## 1. Sobre o projeto

Projeto acadêmico desenvolvido para a unidade curricular Fundamentos de Ciência de Dados, do curso de Análise e Desenvolvimento de Sistemas.

O trabalho apresenta o desenvolvimento de um modelo de classificação de sentimentos utilizando Processamento de Linguagem Natural (PLN) e redes neurais profundas. A solução utiliza o BERTimbau Base, modelo pré-treinado para o português brasileiro, ajustado para classificar avaliações de consumidores em três categorias: negativas, neutras e positivas.

## 2. Objetivo

Desenvolver e avaliar um modelo baseado na arquitetura Transformer capaz de classificar comentários de consumidores brasileiros, utilizando avaliações textuais da base pública B2W-Reviews01.

## 3. Estrutura do projeto

A organização dos arquivos no repositório é apresentada a seguir:

```text
analise-sentimentos-consumidores/
│
├── notebooks/
│   ├── TDE_Analise_Sentimentos.ipynb
│   └── Demo_Inferencia.ipynb
│
├── src/
│   └── predict.py
│
├── results/
│   ├── distribuicao_classes_limpa.png
│   ├── perda_treinamento.png
│   ├── desempenho_validacao.png
│   ├── matriz_confusao.png
│   ├── metricas_finais.json
│   └── relatorio_classificacao.txt
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Descrição dos diretórios e arquivos:**

- `notebooks/`: notebooks utilizados no desenvolvimento, treinamento, avaliação e demonstração.
- `src/`: código Python para utilização local do modelo.
- `results/`: gráficos, métricas e relatórios gerados durante os experimentos.
- `requirements.txt`: bibliotecas necessárias à execução local.

A base original e os arquivos do modelo treinado não são armazenados diretamente no GitHub. Eles são obtidos por meio de suas respectivas fontes e links disponibilizados neste documento.

## 4. Tecnologias utilizadas

- Python 3.14.3 no ambiente local.
- PyTorch.
- Hugging Face Transformers.
- BERTimbau Base.
- Pandas e NumPy.
- Scikit-learn.
- Matplotlib e Seaborn.
- Google Colab.
- Visual Studio Code.
- Git e GitHub.

O treinamento foi realizado no Google Colab, utilizando uma GPU NVIDIA Tesla T4. A organização do código e a documentação foram realizadas no Visual Studio Code.

## 5. Base de dados

Foi utilizada a base pública **B2W-Reviews01**, composta por mais de 130 mil avaliações de produtos comercializados na Americanas.com, coletadas entre janeiro e maio de 2018.

**Fonte:** [B2W-Reviews01 — Repositório público](https://github.com/b2w-digital/b2w-reviews01)

**Arquivo:** `B2W-Reviews01.csv`

**Licença:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

Para o desenvolvimento foram utilizados os seguintes campos:

| Campo | Descrição |
|---|---|
| `review_text` | Comentário escrito pelo consumidor. |
| `overall_rating` | Nota atribuída ao produto, de 1 a 5 estrelas. |

As notas foram convertidas em três categorias:

| Notas | Classificação | Código |
|---|---|---:|
| 1 e 2 estrelas | Negativo | 0 |
| 3 estrelas | Neutro | 1 |
| 4 e 5 estrelas | Positivo | 2 |

Os rótulos representam uma aproximação do sentimento baseada na nota atribuída pelo consumidor, não uma anotação manual do conteúdo textual.

## 6. Reprodução completa do projeto

O desenvolvimento completo pode ser reproduzido pelo notebook:

**`TDE_Analise_Sentimentos.ipynb`**

[![Abrir no Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](URL_NOTEBOOK_TREINAMENTO)

### 6.1 Pré-requisitos

Para executar o treinamento, são necessários:

- Conta Google para utilização do Colab.
- Acesso à internet.
- Acesso à base pública B2W-Reviews01.
- GPU disponibilizada pelo Google Colab, preferencialmente NVIDIA Tesla T4.

A disponibilidade de GPU depende dos limites e recursos disponibilizados pelo Colab.

### 6.2 Acessar o notebook

1. Acesse o repositório GitHub.
2. Abra o diretório `notebooks`.
3. Selecione `TDE_Analise_Sentimentos.ipynb`.
4. Clique no botão de abertura pelo Google Colab.
5. Salve uma cópia do notebook no seu Google Drive.

### 6.3 Configurar o ambiente

No Google Colab, acesse:

**Ambiente de execução → Alterar tipo de ambiente de execução**

Selecione GPU como acelerador de hardware, quando disponível.

Execute as células iniciais para verificar o PyTorch, instalar as dependências e configurar os diretórios utilizados durante o experimento.

### 6.4 Obter e carregar a base

O notebook permite utilizar a base no formato XLSX, armazenada no Google Drive, ou a versão CSV disponibilizada na fonte pública.

Para reprodução por terceiros, utilize a versão CSV oficial.

A leitura deve considerar:

- Delimitador: ponto e vírgula (`;`).
- Qualificador de texto: aspas duplas (`"`).
- Colunas: `review_text` e `overall_rating`.

Após o carregamento, o notebook realiza a validação da estrutura e da quantidade de registros.

### 6.5 Executar a preparação dos dados

Execute as células na sequência apresentada no notebook.

O processamento contempla:

1. Remoção de comentários ausentes ou vazios.
2. Validação das notas.
3. Identificação de textos associados a classificações conflitantes.
4. Remoção de duplicações.
5. Conversão das notas em categorias de sentimento.
6. Subamostragem para balanceamento das classes.
7. Divisão estratificada dos conjuntos.

No experimento realizado, foram obtidos:

| Etapa | Registros |
|---|---:|
| Base original | 132.373 |
| Após remoção de comentários vazios | 129.098 |
| Após tratamento de duplicações e conflitos | 126.675 |
| Amostra balanceada | 24.000 |

A amostra balanceada foi dividida da seguinte forma:

| Conjunto | Percentual | Registros |
|---|---:|---:|
| Treinamento | 70% | 16.800 |
| Validação | 15% | 3.600 |
| Teste | 15% | 3.600 |

### 6.6 Executar o treinamento

Após a preparação dos dados, o notebook realiza o carregamento do tokenizer e do BERTimbau Base.

Modelo utilizado:

`neuralmind/bert-base-portuguese-cased`

Configurações do experimento:

| Parâmetro | Valor |
|---|---:|
| Modelo | BERTimbau Base |
| Épocas | 2 |
| Batch size | 8 |
| Learning rate | 0,00002 |
| Comprimento máximo | 128 tokens |
| Otimizador | AdamW |

Para reproduzir o treinamento, verifique se a execução dessa etapa está habilitada no notebook e execute sua célula correspondente.

O treinamento exige processamento computacional significativo. Caso não haja GPU disponível no Colab, recomenda-se aguardar a disponibilização do recurso, em vez de executar o treinamento completo na CPU.

### 6.7 Avaliar o modelo

Após o treinamento, o notebook realiza a avaliação utilizando o conjunto de teste.

São calculadas as métricas:

- Acurácia.
- Precisão.
- Recall.
- F1-score.
- Matriz de confusão.

Os resultados são apresentados em tabelas e gráficos, permitindo analisar o desempenho geral e individual de cada classe.

O modelo selecionado, o tokenizer e os resultados são armazenados para utilização posterior.

**Observação:** devido à natureza do treinamento, podem ocorrer pequenas variações nos resultados ao repetir o experimento.

## 7. Testar o modelo treinado

Para utilizar o modelo sem executar novamente o treinamento, está disponível um notebook independente:

**`Demo_Inferencia.ipynb`**

[![Abrir demonstração no Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](URL_NOTEBOOK_DEMO)

### 7.1 Carregar o modelo

O notebook realiza o download dos arquivos do BERTimbau ajustado por meio de um link público do Google Drive.

Pasta do modelo:

[**Acessar o modelo treinado**](URL_PASTA_MODELO_GOOGLE_DRIVE)

Os arquivos necessários são:

- `config.json`
- `model.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`

### 7.2 Executar a inferência

Após carregar o modelo e o tokenizer:

1. Execute as células do notebook em ordem.
2. Localize a célula de entrada de comentários.
3. Insira uma avaliação de consumidor.
4. Execute a classificação.
5. Consulte o sentimento previsto e as pontuações das três classes.

A demonstração utiliza CPU, não exige a base original e não realiza novo treinamento.

### 7.3 Exemplo de utilização

**Entrada:**

"O produto chegou rapidamente e superou minhas expectativas!"

**Resultado obtido no experimento:**

- Sentimento: Positivo.
- Pontuação para negativo: 0,21%.
- Pontuação para neutro: 4,24%.
- Pontuação para positivo: 95,55%.

As pontuações representam a saída da função Softmax, não probabilidades calibradas de acerto.

## 8. Execução local pelo Visual Studio Code

Também está disponível o script `src/predict.py`, que permite utilizar o modelo treinado diretamente pelo terminal.

Essa modalidade utiliza os arquivos do modelo armazenados localmente e não realiza treinamento.

### 8.1 Clonar o repositório

No terminal, execute:

```powershell
git clone URL_REPOSITORIO
cd analise-sentimentos-consumidores
```

### 8.2 Criar o ambiente virtual

```powershell
py -m venv .venv
```

Ativar no Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 8.3 Instalar as dependências

Atualize o instalador:

```powershell
python -m pip install --upgrade pip
```

Instale o PyTorch para CPU:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Instale as demais bibliotecas:

```powershell
python -m pip install -r requirements.txt
```

### 8.4 Disponibilizar o modelo localmente

Baixe os arquivos da pasta compartilhada do Google Drive e coloque-os no seguinte diretório:

```text
analise-sentimentos-consumidores/
│
└── models/
    └── bertimbau-sentimentos/
        ├── config.json
        ├── model.safetensors
        ├── tokenizer.json
        └── tokenizer_config.json
```

A pasta `models/` não é enviada ao GitHub devido ao tamanho dos pesos do modelo.

### 8.5 Executar a classificação

Com o ambiente virtual ativado e os arquivos do modelo disponíveis, execute:

```powershell
python -m src.predict
```

O programa solicitará um comentário e apresentará a classificação e as pontuações correspondentes.

Para encerrar a execução, digite `sair`.

A execução local utiliza CPU e depende da memória disponível no equipamento.

## 9. Resultados

No conjunto de teste, composto por 3.600 avaliações, o modelo apresentou:

| Métrica | Resultado |
|---|---:|
| Acurácia | 77,50% |
| Precisão macro | 77,09% |
| Recall macro | 77,50% |
| F1-score macro | 77,18% |

### Desempenho por classe

| Classe | Precisão | Recall | F1-score |
|---|---:|---:|---:|
| Negativo | 82,80% | 88,25% | 85,44% |
| Neutro | 69,85% | 62,17% | 65,78% |
| Positivo | 78,61% | 82,08% | 80,31% |

### Visualizações

**Distribuição das classes após limpeza**

![Distribuição das classes](results/distribuicao_classes_limpa.png)

**Evolução da perda durante o treinamento**

![Perda do treinamento](results/perda_treinamento.png)

**Desempenho durante a validação**

![Desempenho da validação](results/desempenho_validacao.png)

**Matriz de confusão**

![Matriz de confusão](results/matriz_confusao.png)

## 10. Limitações

A classificação dos sentimentos foi construída a partir das notas atribuídas pelos consumidores. Portanto, as categorias representam uma aproximação do sentimento e não classificações independentes realizadas por especialistas.

A classe neutra apresentou maior dificuldade de identificação, devido à diversidade de opiniões presentes nas avaliações de três estrelas.

O balanceamento também alterou a distribuição original das classes, e os resultados não devem ser generalizados automaticamente para outras plataformas, períodos ou populações.

Além disso, o experimento utilizou duas épocas e uma única configuração de hiperparâmetros, sem comparação com outros classificadores.

## 11. Integrantes

Trabalho desenvolvido em grupo por:

- Alexandre Kauê Lima Amorim
- Jó Brandão Pimentel
- Phellipe Duarte Araújo
- Sara Victória da Costa Silva

**Instituição:** Centro Universitário de Ciências e Tecnologia do Maranhão (UNIFACEMA).

**Curso:** Análise e Desenvolvimento de Sistemas.

**Unidade curricular:** Fundamentos de Ciência de Dados.

**Professor:** Nayron Morais de Almeida.

## 12. Referências

DEVLIN, Jacob; CHANG, Ming-Wei; LEE, Kenton; TOUTANOVA, Kristina. BERT: pre-training of deep bidirectional transformers for language understanding. In: CONFERENCE OF THE NORTH AMERICAN CHAPTER OF THE ASSOCIATION FOR COMPUTATIONAL LINGUISTICS: HUMAN LANGUAGE TECHNOLOGIES, 2019, Minneapolis. Proceedings [...]. Minneapolis: Association for Computational Linguistics, 2019. p. 4171–4186. DOI: https://doi.org/10.18653/v1/N19-1423.

HUGGING FACE. Text classification. Transformers documentation. Disponível em: https://huggingface.co/docs/transformers/tasks/sequence_classification.

REAL, Livy; OSHIRO, Marcio; MAFRA, Alexandre. B2W-Reviews01: an open product reviews corpus. In: SYMPOSIUM IN INFORMATION AND HUMAN LANGUAGE TECHNOLOGY (STIL), 12., 2019. Proceedings [...]. 2019. Disponível em: https://github.com/americanas-tech/b2w-reviews01.

SOUZA, Fábio; NOGUEIRA, Rodrigo; LOTUFO, Roberto A. BERTimbau: pretrained BERT models for Brazilian Portuguese. In: CERRI, Ricardo; PRATI, Ronaldo C. (ed.). Intelligent systems: 9th Brazilian Conference, BRACIS 2020. Cham: Springer, 2020. p. 403–417. DOI: https://doi.org/10.1007/978-3-030-61377-8_28.

---

**Licença da base:** B2W-Reviews01, CC BY-NC-SA 4.0. Consulte as condições de utilização e redistribuição no repositório de origem.

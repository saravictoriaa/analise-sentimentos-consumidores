# Análise de Sentimentos e Satisfação dos Consumidores

Desenvolvimento de um classificador de sentimentos baseado em Transformers, utilizando o modelo BERTimbau para identificar avaliações de consumidores em português brasileiro nas categorias **Negativo, Neutro e Positivo**.

## 1. Sobre o projeto

O crescimento do comércio eletrônico ampliou significativamente o volume de avaliações publicadas por consumidores sobre produtos e experiências de compra. Esses comentários representam uma fonte de informações sobre a satisfação dos clientes, mas seu grande volume dificulta a análise manual e a identificação de padrões.

Este projeto propõe o desenvolvimento de um classificador automático de sentimentos utilizando Processamento de Linguagem Natural (PLN) e redes neurais baseadas na arquitetura Transformers.

Para isso, foi utilizado o BERTimbau Base, modelo pré-treinado para o português brasileiro, ajustado por meio de *fine-tuning* com avaliações da base pública B2W-Reviews01.

## 2. Objetivo

Desenvolver e avaliar um modelo de classificação de sentimentos capaz de analisar comentários de consumidores e classificá-los em três categorias:

- **Negativo:** avaliações associadas a experiências ou opiniões desfavoráveis.
- **Neutro:** avaliações associadas a opiniões intermediárias.
- **Positivo:** avaliações associadas a experiências ou opiniões favoráveis.

O projeto também contempla a preparação dos dados, o treinamento do modelo, a avaliação de desempenho e a disponibilização de uma rotina para classificar novos comentários.

## 3. Estrutura do repositório

O projeto está organizado da seguinte maneira:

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

**Organização dos principais diretórios:**

- `notebooks/`: contém o notebook de desenvolvimento e treinamento e o notebook de demonstração de inferência.
- `src/`: contém o script Python para execução local do classificador.
- `results/`: armazena os gráficos, as métricas e os relatórios gerados durante os experimentos.
- `requirements.txt`: registra as dependências utilizadas no projeto.
- `.gitignore`: define os arquivos e diretórios que não devem ser enviados ao GitHub.

**Arquivos externos ao repositório:**

A base de dados original e os arquivos do modelo treinado são mantidos fora do GitHub. A base é disponibilizada por sua fonte pública e pelo link de acesso utilizado no projeto. Os pesos do modelo são disponibilizados pelo Google Drive.

Essa organização evita versionar arquivos de grande porte, especialmente o `model.safetensors`, que possui aproximadamente 436 MB.

## 4. Tecnologias e ferramentas utilizadas

| Tecnologia ou ferramenta | Aplicação no projeto |
|---|---|
| Python | Linguagem principal de desenvolvimento |
| PyTorch | Implementação e treinamento da rede neural |
| Hugging Face Transformers | Carregamento e ajuste fino do BERTimbau |
| BERTimbau Base | Modelo de linguagem pré-treinado em português brasileiro |
| Pandas | Leitura, inspeção e preparação dos dados |
| Scikit-learn | Divisão dos dados e cálculo das métricas |
| Matplotlib | Geração dos gráficos de análise |
| Google Colab | Execução do treinamento em ambiente com GPU |
| Google Drive | Armazenamento da base e do modelo treinado |
| Visual Studio Code | Desenvolvimento e execução local |
| Git e GitHub | Versionamento e disponibilização do código |

## 5. Base de dados

Foi utilizada a base pública **B2W-Reviews01**, composta por avaliações de produtos comercializados na Americanas.com, coletadas entre janeiro e maio de 2018.

A base original contém 132.373 registros. Para o experimento, foram utilizados dois campos:

- `review_text`: texto do comentário publicado pelo consumidor.
- `overall_rating`: nota atribuída ao produto, de uma a cinco estrelas.

O arquivo utilizado no desenvolvimento foi disponibilizado no formato XLSX, com a planilha `B2W-Reviews01`.

**Acesso à base:**

- Fonte do conjunto de dados: https://github.com/americanas-tech/b2w-reviews01
- Arquivo XLSX utilizado no experimento: [https://docs.google.com/spreadsheets/d/1CW8pk9vmMX_H6Zq0zF6XEaqQRZXFJL6F/edit?usp=sharing&ouid=102359058291878342111&rtpof=true&sd=true]

### 5.1 Preparação dos dados

O processamento contemplou as seguintes etapas:

1. Leitura dos campos necessários à classificação.
2. Identificação e remoção de comentários vazios.
3. Identificação de registros duplicados.
4. Remoção de registros pertencentes a grupos com classificações divergentes.
5. Construção dos rótulos de sentimento a partir das notas.
6. Balanceamento das classes por subamostragem aleatória.
7. Divisão estratificada em conjuntos de treinamento, validação e teste.

Após a limpeza, foram mantidas 126.675 avaliações.

### 5.2 Construção dos rótulos

Como a base original apresenta notas, mas não possui classificação textual de sentimentos, foram estabelecidos os seguintes critérios:

| Nota | Sentimento | Rótulo |
|---|---|---|
| 1 e 2 estrelas | Negativo | 0 |
| 3 estrelas | Neutro | 1 |
| 4 e 5 estrelas | Positivo | 2 |

Essa classificação é indireta, pois a nota atribuída ao produto pode não representar integralmente o sentimento expresso no comentário.

### 5.3 Distribuição das classes

Após a limpeza, a distribuição original apresentou predominância de avaliações positivas.

| Sentimento | Quantidade | Percentual |
|---|---:|---:|
| Negativo | 32.593 | 25,73% |
| Neutro | 15.839 | 12,50% |
| Positivo | 78.243 | 61,77% |
| **Total** | **126.675** | **100,00%** |

Para reduzir o desequilíbrio entre as categorias, foi aplicada subamostragem aleatória, selecionando 8.000 avaliações de cada classe, com semente aleatória 42.

A amostra final totalizou 24.000 registros, divididos de forma estratificada:

| Conjunto | Quantidade | Percentual |
|---|---:|---:|
| Treinamento | 16.800 | 70% |
| Validação | 3.600 | 15% |
| Teste | 3.600 | 15% |
| **Total** | **24.000** | **100%** |

## 6. Arquitetura e configuração do modelo

Foi utilizado o **BERTimbau Base**, identificado pelo checkpoint:

`neuralmind/bert-base-portuguese-cased`

O BERTimbau é baseado na arquitetura BERT e foi pré-treinado para o português brasileiro. O modelo utiliza representações contextuais bidirecionais, permitindo considerar as relações entre as palavras durante o processamento textual.

Para a tarefa de classificação, foi utilizada a classe `AutoModelForSequenceClassification`, configurada para três categorias.

Os comentários foram processados pelo tokenizador correspondente, com as seguintes configurações:

| Parâmetro | Configuração |
|---|---|
| Modelo | BERTimbau Base |
| Checkpoint | `neuralmind/bert-base-portuguese-cased` |
| Classes de saída | 3 |
| Comprimento máximo | 128 tokens |
| Padding | Ativado |
| Truncation | Ativado |

### 6.1 Configurações de treinamento

O treinamento foi realizado no Google Colab, utilizando uma GPU NVIDIA Tesla T4.

| Parâmetro | Configuração |
|---|---|
| Épocas | 2 |
| Batch size | 8 |
| Taxa de aprendizado | 0,00002 (2 × 10⁻⁵) |
| Otimizador | AdamW |
| Gradient clipping | 1,0 |
| Ambiente de treinamento | Google Colab |
| Acelerador | NVIDIA Tesla T4 |

Ao final de cada época, o modelo foi avaliado no conjunto de validação. A segunda época apresentou o melhor F1-score macro e foi selecionada para a avaliação final.

Os pesos e os arquivos do tokenizador foram salvos para utilização posterior, sem necessidade de repetir o treinamento.

## 7. Reprodução do treinamento no Google Colab

O desenvolvimento, o processamento dos dados e o treinamento podem ser reproduzidos pelo notebook principal:

**Notebook de desenvolvimento e treinamento:** [https://colab.research.google.com/drive/11lMuvw_Z2j-pBSuHa1gby1trFn6W22yZ?usp=sharing]

Para reproduzir o experimento:

1. Acesse o repositório do projeto no GitHub.
2. Abra o arquivo `notebooks/TDE_Analise_Sentimentos.ipynb` no Google Colab.
3. Configure o ambiente de execução para utilizar GPU.
4. Execute as células iniciais para instalação das dependências e configuração dos diretórios.
5. Disponibilize o arquivo XLSX da base B2W-Reviews01 no local configurado pelo notebook.
6. Execute as etapas de inspeção, limpeza e preparação dos dados.
7. Realize a construção dos rótulos, o balanceamento e a divisão estratificada.
8. Carregue o tokenizador e o modelo BERTimbau Base.
9. Execute o ajuste fino durante duas épocas.
10. Realize a avaliação no conjunto de teste e gere as métricas e a matriz de confusão.
11. Salve os arquivos do modelo treinado e os resultados obtidos.

O experimento original utilizou 24.000 registros, distribuídos entre treinamento, validação e teste conforme apresentado na Seção 5.3.

A reprodução pode apresentar pequenas variações nos resultados em função da aleatoriedade inerente ao treinamento.

## 8. Demonstração de inferência no Google Colab

Para utilizar o modelo já treinado sem repetir o processo de treinamento, está disponível um notebook específico para demonstração.

**Notebook de demonstração:** [https://colab.research.google.com/drive/1eEWLx649ThtICwXsfL5yqrq5eck59C0b?usp=sharing]

O notebook realiza o download dos arquivos do modelo armazenados no Google Drive, carrega o tokenizador e os pesos da rede neural e disponibiliza a classificação de novos comentários.

A execução consiste em:

1. Abrir o notebook `Demo_Inferencia.ipynb` no Google Colab.
2. Executar as células de instalação das dependências.
3. Realizar o download dos arquivos do modelo.
4. Carregar o BERTimbau e o tokenizador.
5. Informar um comentário de consumidor.
6. Executar a inferência e visualizar a classe prevista e as pontuações correspondentes.

A demonstração utiliza CPU e não necessita da base original nem de GPU.

**Acesso aos arquivos do modelo treinado:** [https://drive.google.com/drive/folders/1NJydoiG5IYnF9668Ngu8u-kc04LUd_W3?usp=sharing]

## 9. Execução local no Visual Studio Code

O projeto também disponibiliza o script `src/predict.py`, que permite realizar a classificação de novos comentários diretamente no ambiente local, utilizando o modelo BERTimbau previamente treinado.

Essa execução corresponde exclusivamente à etapa de inferência, não exigindo novo treinamento ou acesso à base de dados original.

### 9.1 Pré-requisitos

Antes de iniciar, é necessário possuir:

- Python instalado;
- Visual Studio Code;
- Git instalado;
- Repositório do projeto clonado no computador;
- Arquivos do modelo treinado, disponibilizados no Google Drive.

O ambiente local utilizado no desenvolvimento foi configurado com Python 3.14.3 e ambiente virtual, utilizando execução em CPU.

### 9.2 Clonagem do repositório

No terminal PowerShell, execute:

```powershell
git clone https://github.com/saravictoriaa/analise-sentimentos-consumidores
cd analise-sentimentos-consumidores
```

### 9.3 Configuração do ambiente virtual

Crie o ambiente virtual:

```powershell
py -m venv .venv
```

Ative o ambiente:

```powershell
.venv\Scripts\Activate.ps1
```

Atualize o gerenciador de pacotes:

```powershell
python -m pip install --upgrade pip
```

### 9.4 Instalação das dependências

Com o ambiente virtual ativado, instale as bibliotecas descritas em `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

Caso o PyTorch não esteja incluído no arquivo de dependências, instale uma versão compatível com o ambiente. Para uma instalação em CPU no Windows, pode ser utilizada a distribuição correspondente disponível no site oficial do PyTorch.

### 9.5 Obtenção e organização do modelo

Acesse o link do Google Drive disponibilizado na Seção 8 e baixe os seguintes arquivos:

- `config.json`
- `model.safetensors`
- `tokenizer_config.json`
- `tokenizer.json`

Na raiz do projeto, crie a seguinte estrutura:

```text
analise-sentimentos-consumidores/
│
├── models/
│   └── bertimbau-sentimentos/
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer_config.json
│       └── tokenizer.json
│
├── src/
│   └── predict.py
│
├── requirements.txt
└── README.md
```

Os quatro arquivos devem estar diretamente dentro de `models/bertimbau-sentimentos/`, respeitando seus nomes originais.

### 9.6 Execução do classificador

Com os arquivos organizados e as dependências instaladas, execute o comando abaixo no terminal, a partir da raiz do projeto:

```powershell
python -m src.predict
```

O programa carregará os pesos do modelo e o tokenizador armazenados localmente. Em seguida, permitirá informar um comentário de consumidor e apresentará a classificação prevista em uma das três categorias:

- Negativo;
- Neutro;
- Positivo.

Também serão exibidas as pontuações correspondentes a cada categoria, calculadas a partir da saída da função softmax.

**Observações:**

- A execução local utiliza o modelo previamente treinado, sem necessidade de repetir o ajuste fino.
- Não é necessário utilizar GPU nem carregar a base B2W-Reviews01 para realizar inferências.
- Os arquivos do modelo devem ser obtidos pelo link do Google Drive indicado na Seção 8.
- O diretório `models/` deve permanecer local e não precisa ser enviado ao repositório GitHub.

## 10. Resultados obtidos

Após o treinamento e a avaliação no conjunto de teste, composto por 3.600 comentários, o modelo apresentou os seguintes resultados:

| Métrica | Resultado |
|---|---:|
| Acurácia | 77,50% |
| Precisão macro | 0,7709 |
| Recall macro | 0,7750 |
| F1-score macro | 0,7718 |

### 10.1 Desempenho por categoria

| Classe | Precisão | Recall | F1-score |
|---|---:|---:|---:|
| Negativo | 0,8280 | 0,8825 | 0,8544 |
| Neutro | 0,6985 | 0,6217 | 0,6578 |
| Positivo | 0,7861 | 0,8208 | 0,8031 |

A classe negativa apresentou o melhor F1-score, enquanto a classe neutra apresentou maior dificuldade de identificação.

### 10.2 Arquivos de resultados

Os resultados gerados durante os experimentos estão disponíveis no diretório `results/`:

- `distribuicao_classes_limpa.png`: distribuição das categorias após a limpeza.
- `perda_treinamento.png`: evolução da perda durante o treinamento.
- `desempenho_validacao.png`: evolução da acurácia e do F1-score macro na validação.
- `matriz_confusao.png`: distribuição dos acertos e erros do classificador.
- `metricas_finais.json`: métricas finais da avaliação.
- `relatorio_classificacao.txt`: relatório de classificação por categoria.

## 11. Limitações do projeto

Os resultados devem ser interpretados considerando algumas limitações metodológicas:

- **Rotulagem indireta:** as categorias foram construídas a partir das notas atribuídas aos produtos, sem anotação manual dos sentimentos expressos nos comentários.
- **Balanceamento:** a subamostragem reduziu a representação da frequência natural das classes na base original.
- **Origem dos dados:** as avaliações pertencem a uma única plataforma e a um período específico.
- **Comprimento das sequências:** o limite de 128 tokens pode ocasionar o truncamento de comentários extensos.
- **Configuração experimental:** o treinamento foi realizado durante duas épocas e com uma única configuração de hiperparâmetros, sem comparação com modelos tradicionais ou validação cruzada.

Essas limitações delimitam o alcance dos resultados e indicam possibilidades de aperfeiçoamento do modelo.

## 12. Integrantes

- Alexandre Kauê Lima Amorim
- Jó Brandão Pimentel
- Phellipe Duarte Araújo
- Sara Victória da Costa Silva

## 13. Referências

DEVLIN, Jacob; CHANG, Ming-Wei; LEE, Kenton; TOUTANOVA, Kristina. BERT: pre-training of deep bidirectional transformers for language understanding. In: CONFERENCE OF THE NORTH AMERICAN CHAPTER OF THE ASSOCIATION FOR COMPUTATIONAL LINGUISTICS: HUMAN LANGUAGE TECHNOLOGIES, 2019, Minneapolis. Proceedings [...]. Minneapolis: Association for Computational Linguistics, 2019. p. 4171–4186. DOI: https://doi.org/10.18653/v1/N19-1423.

HUGGING FACE. Text classification. Transformers documentation. Disponível em: https://huggingface.co/docs/transformers/tasks/sequence_classification.

REAL, Livy; OSHIRO, Marcio; MAFRA, Alexandre. B2W-Reviews01: an open product reviews corpus. In: SYMPOSIUM IN INFORMATION AND HUMAN LANGUAGE TECHNOLOGY (STIL), 12., 2019. Proceedings [...]. 2019. Disponível em: https://github.com/americanas-tech/b2w-reviews01.

SOUZA, Fábio; NOGUEIRA, Rodrigo; LOTUFO, Roberto A. BERTimbau: pretrained BERT models for Brazilian Portuguese. In: CERRI, Ricardo; PRATI, Ronaldo C. (ed.). Intelligent systems: 9th Brazilian Conference, BRACIS 2020. Cham: Springer, 2020. p. 403–417. (Lecture Notes in Computer Science, v. 12319). DOI: https://doi.org/10.1007/978-3-030-61377-8_28.
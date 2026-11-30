
# Análise de Sentimentos e Satisfação dos Consumidores

## 1. Sobre o projeto

Projeto acadêmico desenvolvido para a unidade curricular Fundamentos de Ciência de Dados, do curso de Análise e Desenvolvimento de Sistemas.

A proposta consiste no desenvolvimento de uma rede neural profunda baseada em Transformers, capaz de analisar avaliações de consumidores brasileiros e classificá-las em três categorias: positivas, negativas e neutras.

## 2. Objetivo

Aplicar técnicas de Processamento de Linguagem Natural (PLN) e redes neurais profundas para identificar padrões de satisfação e insatisfação em avaliações de consumidores.

## 3. Base de dados

Foi utilizada a base pública B2W-Reviews01, composta por avaliações de produtos realizadas por consumidores brasileiros.

**Fonte:** [B2W-Reviews01 — Americanas Tech](https://github.com/americanas-tech/b2w-reviews01)

Foram utilizados os campos:
- `review_text`: comentário escrito pelo consumidor.
- `overall_rating`: nota atribuída ao produto.

As notas foram convertidas em três categorias:

| Nota | Classificação |
|---|---|
| 1 e 2 estrelas | Negativo |
| 3 estrelas | Neutro |
| 4 e 5 estrelas | Positivo |

## 4. Tecnologias utilizadas

- Python
- PyTorch
- Hugging Face Transformers
- BERTimbau Base
- Pandas
- Scikit-learn
- Matplotlib
- Google Colab

## 5. Metodologia

O desenvolvimento foi dividido nas seguintes etapas:

1. Inspeção e análise exploratória da base de dados.
2. Limpeza dos comentários e remoção de duplicações.
3. Construção dos rótulos de sentimento.
4. Balanceamento das classes.
5. Divisão dos dados em treinamento, validação e teste.
6. Tokenização dos textos utilizando o tokenizer BERTimbau.
7. Ajuste fino (fine-tuning) da rede neural.
8. Avaliação do modelo e realização de inferências.

O treinamento foi executado no Google Colab, utilizando uma GPU NVIDIA Tesla T4.

## 6. Resultados

O modelo foi avaliado com 3.600 registros reservados para teste.

| Métrica | Resultado |
|---|---:|
| Acurácia | 77,50% |
| Precisão macro | 77,09% |
| Recall macro | 77,50% |
| F1-score macro | 77,18% |

### Resultados por classe

| Classe | Precisão | Recall | F1-score |
|---|---:|---:|---:|
| Negativo | 82,80% | 88,25% | 85,44% |
| Neutro | 69,85% | 62,17% | 65,78% |
| Positivo | 78,61% | 82,08% | 80,31% |

### Visualizações

**Distribuição das classes após limpeza**

![Distribuição das classes](results/distribuicao_classes_limpa.png)

**Perda durante o treinamento**

![Perda do treinamento](results/perda_treinamento.png)

**Desempenho durante a validação**

![Desempenho da validação](results/desempenho_validacao.png)

**Matriz de confusão**

![Matriz de confusão](results/matriz_confusao.png)

## 7. Demonstração do modelo

O modelo treinado está disponibilizado para utilização por meio de um notebook independente.

### Notebook de desenvolvimento

[**Abrir notebook de treinamento no Google Colab**](LINK_NOTEBOOK_TREINAMENTO)

### Testar o modelo

[**Abrir demonstração de inferência no Google Colab**](LINK_NOTEBOOK_DEMO)

### Modelo treinado

[**Acessar os arquivos do modelo BERTimbau**](LINK_MODELO_GOOGLE_DRIVE)

## 8. Limitações

Os rótulos de sentimento foram derivados das notas atribuídas pelos consumidores, não de classificações manuais realizadas por especialistas.

Essa abordagem representa uma aproximação do sentimento expresso nos comentários e pode gerar divergências, especialmente nas avaliações neutras.

O modelo também pode apresentar dificuldades com ironias, ambiguidades e comentários que expressem sentimentos mistos.

## 9. Autoria

Trabalho desenvolvido em grupo como Trabalho Discente Efetivo (TDE) da unidade curricular Fundamentos de Ciência de Dados.

**Instituição:** UNIFACEMA

**Curso:** Análise e Desenvolvimento de Sistemas

**Professor:** Nayron Morais Almeida

## 10. Referências

- B2W-REVIEWS01. Base pública de avaliações de consumidores. Americanas Tech. Disponível em: https://github.com/americanas-tech/b2w-reviews01.
- SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. Portuguese Named Entity Recognition using BERT-CRF. 2020.
- HUGGING FACE. Transformers Documentation. Disponível em: https://huggingface.co/docs/transformers.
- PYTORCH. PyTorch Documentation. Disponível em: https://pytorch.org/docs/.

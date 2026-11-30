
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)



# CONFIGURAÇÕES
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models" / "bertimbau-sentimentos"

MAX_LENGTH = 128


# CARREGAMENTO DO MODELO
def carregar_modelo(model_dir=MODEL_DIR):

    model_dir = Path(model_dir)

    arquivos_necessarios = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json"
    ]

    for arquivo in arquivos_necessarios:

        if not (model_dir / arquivo).exists():
            raise FileNotFoundError(
                f"Arquivo não encontrado: {model_dir / arquivo}\n"
                "Baixe o modelo treinado do Google Drive "
                "e coloque-o no diretório models/bertimbau-sentimentos."
            )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        local_files_only=True
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device



# INFERÊNCIA
def prever_sentimento(
    texto,
    tokenizer,
    model,
    device,
    max_length=MAX_LENGTH
):

    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("Digite um comentário válido.")

    entradas = tokenizer(
        texto,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    entradas = {
        chave: valor.to(device)
        for chave, valor in entradas.items()
    }

    with torch.inference_mode():

        outputs = model(**entradas)

        probabilidades = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    classe = int(
        torch.argmax(probabilidades).item()
    )

    classes = {
        int(chave): valor
        for chave, valor in model.config.id2label.items()
    }

    return {
        "texto": texto,
        "sentimento": classes[classe],
        "pontuacoes": {
            classes[i]: round(
                float(probabilidades[i].item()) * 100,
                2
            )
            for i in range(3)
        }
    }



# EXECUÇÃO DIRETA
def main():

    print("=" * 55)
    print("ANÁLISE DE SENTIMENTOS DOS CONSUMIDORES")
    print("=" * 55)

    tokenizer, model, device = carregar_modelo()

    print(f"\nModelo carregado em: {device}")
    print("\nDigite 'sair' para encerrar.")

    while True:

        texto = input("\nDigite uma avaliação: ").strip()

        if texto.lower() in ["sair", "exit"]:
            print("Encerrando aplicação.")
            break

        try:

            resultado = prever_sentimento(
                texto,
                tokenizer,
                model,
                device
            )

            print("\nSentimento:", resultado["sentimento"])

            print("\nPontuações:")

            for classe, valor in resultado["pontuacoes"].items():
                print(f"{classe}: {valor:.2f}%")

        except ValueError as erro:
            print(f"Erro: {erro}")


if __name__ == "__main__":
    main()

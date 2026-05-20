from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data_processing import build_idx_to_word, build_vocab, load_dataset, QNDataset
from src.model import SimpleRNN

logger = logging.getLogger(__name__)


def train_model(
    model: SimpleRNN,
    dataloader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-4,
    device: str = "cpu",
) -> SimpleRNN:
    """
    Train the model on the provided dataloader.

    Args:
        model: The neural network model.
        dataloader: DataLoader returning (question, answer) batches.
        epochs: Number of training epochs.
        lr: Learning rate.
        device: Device name, e.g. 'cpu' or 'cuda'.

    Returns:
        The trained model.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for question, answer in dataloader:
            question = question.to(device)
            answer = answer.to(device)

            optimizer.zero_grad()
            output = model(question)

            # Notebook behavior: use the first token of the answer as the class label.
            target = answer[:, 0]

            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            logger.info("Epoch %d/%d | Loss: %.4f", epoch + 1, epochs, total_loss)

    return model


def main() -> None:
    """
    Example training entry point.
    """
    csv_path = "data/gk_qna_dataset.csv"
    df = load_dataset(csv_path)
    vocab = build_vocab(df)
    dataset = QNDataset(df, vocab)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    model = SimpleRNN(vocab_size=len(vocab))
    trained_model = train_model(model, dataloader)

    torch.save(
        {
            "model_state_dict": trained_model.state_dict(),
            "vocab": vocab,
        },
        "artifacts/model.pt",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
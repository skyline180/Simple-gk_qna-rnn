from __future__ import annotations

import torch
import torch.nn as nn


class SimpleRNN(nn.Module):
    """
    Simple RNN-based classifier for predicting a single answer token.

    This matches the behavior in your notebook:
    the final hidden state is mapped to vocabulary logits.
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 50, hidden_size: int = 64):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, question: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            question: Tensor of shape (batch_size, sequence_length).

        Returns:
            Logits tensor of shape (batch_size, vocab_size).
        """
        embedded = self.embedding(question)
        _, hidden = self.rnn(embedded)
        logits = self.fc(hidden.squeeze(0))
        return logits
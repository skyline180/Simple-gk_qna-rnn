from __future__ import annotations

import logging
from typing import Dict

import torch

from src.data_processing import text_to_indices, build_idx_to_word
from src.model import SimpleRNN

logger = logging.getLogger(__name__)


def predict_answer(
    question_text: str,
    model: SimpleRNN,
    vocab: Dict[str, int],
    idx_to_word: Dict[int, str],
    device: str = "cpu",
) -> str:
    """
    Predict the most likely answer token for a question.

    Args:
        question_text: Input question.
        model: Trained model.
        vocab: Token-to-index dictionary.
        idx_to_word: Index-to-token dictionary.
        device: Device to run inference on.

    Returns:
        Predicted answer token as a string.
    """
    model.eval()
    indices = text_to_indices(question_text, vocab)

    if not indices:
        logger.warning("Received empty question after tokenization.")
        return "<UNK>"

    x = torch.tensor(indices, dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        pred_idx = torch.argmax(logits, dim=1).item()

    return idx_to_word.get(pred_idx, "<UNK>")
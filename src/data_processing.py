from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

UNK_TOKEN = "<UNK>"
PAD_TOKEN = "<PAD>"


def tokenize(text: str) -> List[str]:
    """
    Convert raw text into a list of normalized tokens.

    Steps:
        1. Lowercase the text
        2. Remove quotes
        3. Remove punctuation and special characters
        4. Collapse repeated whitespace
        5. Split into tokens

    Args:
        text: Input text string.

    Returns:
        A list of word tokens.

    Raises:
        TypeError: If `text` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected text to be str, got {type(text).__name__}")

    text = text.lower()
    text = re.sub(r"""["']""", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text.split() if text else []


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """
    Load the question-answer dataset from a CSV file.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        A pandas DataFrame containing the dataset.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing.
        Exception: For other read errors.
    """
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        logger.exception("Failed to read dataset from %s", csv_path)
        raise exc

    required_cols = {"question", "answer"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    return df


def build_vocab(
    df: pd.DataFrame,
    question_col: str = "question",
    answer_col: str = "answer",
    min_freq: int = 1,
) -> Dict[str, int]:
    """
    Build a token-to-index vocabulary from question and answer columns.

    Args:
        df: DataFrame containing the dataset.
        question_col: Name of the question column.
        answer_col: Name of the answer column.
        min_freq: Minimum token frequency required to be included.

    Returns:
        A dictionary mapping tokens to integer IDs.

    Raises:
        ValueError: If required columns are missing or min_freq is invalid.
    """
    if min_freq < 1:
        raise ValueError("min_freq must be >= 1")

    required_cols = {question_col, answer_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    token_counts: Dict[str, int] = {}

    for _, row in df.iterrows():
        try:
            question_tokens = tokenize(str(row[question_col]))
            answer_tokens = tokenize(str(row[answer_col]))
            tokens = question_tokens + answer_tokens

            for token in tokens:
                token_counts[token] = token_counts.get(token, 0) + 1
        except Exception as exc:
            logger.exception("Failed while processing row for vocabulary build")
            raise exc

    vocab: Dict[str, int] = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1,
    }

    for token, freq in sorted(token_counts.items()):
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)

    return vocab


def text_to_indices(text: str, vocab: Dict[str, int]) -> List[int]:
    """
    Convert a text string into a list of vocabulary indices.

    Args:
        text: Input text string.
        vocab: Token-to-index vocabulary.

    Returns:
        List of integer token IDs.

    Raises:
        KeyError: If UNK token is not present in the vocabulary.
        TypeError: If vocab is invalid.
    """
    if not isinstance(vocab, dict):
        raise TypeError(f"Expected vocab to be dict, got {type(vocab).__name__}")

    if UNK_TOKEN not in vocab:
        raise KeyError(f"'{UNK_TOKEN}' must exist in vocab")

    return [vocab.get(token, vocab[UNK_TOKEN]) for token in tokenize(text)]


def build_idx_to_word(vocab: Dict[str, int]) -> Dict[int, str]:
    """
    Reverse the vocabulary mapping.

    Args:
        vocab: Token-to-index vocabulary.

    Returns:
        A dictionary mapping integer IDs to tokens.
    """
    return {idx: word for word, idx in vocab.items()}


class QNDataset(Dataset):
    """
    Dataset for question-answer pairs.

    Each item returns:
        - question_tensor: token IDs for the question
        - answer_tensor: token IDs for the answer

    Note:
        Your original notebook trains on the first answer token only.
        This dataset keeps the full answer sequence, so you can still
        preserve that behavior or extend it later.
    """

    def __init__(self, df: pd.DataFrame, vocab: Dict[str, int]):
        if "question" not in df.columns or "answer" not in df.columns:
            raise ValueError("DataFrame must contain 'question' and 'answer' columns")

        self.df = df.reset_index(drop=True)
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self.df):
            raise IndexError(f"Index {index} out of range")

        question_text = str(self.df.iloc[index]["question"])
        answer_text = str(self.df.iloc[index]["answer"])

        question_ids = text_to_indices(question_text, self.vocab)
        answer_ids = text_to_indices(answer_text, self.vocab)

        if not question_ids:
            raise ValueError(f"Empty tokenized question at index {index}")
        if not answer_ids:
            raise ValueError(f"Empty tokenized answer at index {index}")

        return torch.tensor(question_ids, dtype=torch.long), torch.tensor(
            answer_ids, dtype=torch.long
        )
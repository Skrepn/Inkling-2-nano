"""Trains a byte-level BPE tokenizer on the TinyStories train split."""


import argparse
from collections.abc import Iterator
from pathlib import Path

from datasets import Dataset, load_dataset
from tokenizers import (
    Tokenizer, decoders, models, pre_tokenizers, trainers
)

DATA_DIR = Path(__file__).resolve().parent / "tinystories"
EOS = "<|eos|>"  # Documents separator, put after every story.


def batches(ds: Dataset, batch_size: int = 1000) -> Iterator[list[str]]:
    """Yields story texts in batches of the specifies size.
    
    Args:
        ds: Dataset containing story texts.
        batch_size: Number of stories in each batch.
    
    Yields:
        A list of story text.
    """
    # Iterate over the dataset without loading all texts into memory.
    for batch in ds.iter(batch_size=batch_size):
        # Extract the "text" column and yield its list of strings.
        yield batch["text"]


def main() -> None:
    """Trains a tokenizer and saves it to data_dir/tokenizer.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=DATA_DIR)
    parser.add_argument("--vocab_size", type=int, default=8192)
    # Optional limit on the number of training stories.
    parser.add_argument("--max_stories", type=int, default=None)
    args = parser.parse_args()

    # Load the training split of the TinyStories dataset from Hugging Face.
    ds = load_dataset("roneneldan/TinyStories", split="train")
    if args.max_stories is not None:
        ds = ds.select(range(args.max_stories))

    # Create a BPE tokenizer.
    tokenizer = Tokenizer(models.BPE())
    # Split input text into UTF-8 bytes before applying BPE.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    # Configure the decoder to convert byte-level tokens into text.
    tokenizer.decoder = decoders.ByteLevel()
    # Configure the BPE training.
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=[EOS],
        # Include all possible byte values in the initial alphabet.
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    # Train the tokenizer using batches of story texts.
    tokenizer.train_from_iterator(
        batches(ds), 
        trainer=trainer, 
        length=len(ds),
    )
    args.data_dir.mkdir(parents=True, exist_ok=True)
    path = args.data_dir / "tokenizer.json"
    tokenizer.save(str(path))
    print(f"saved {path}: {tokenizer.get_vocab_size()} tokens")


if __name__ == "__main__":
    main()

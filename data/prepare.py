"""Tokenizes TinyStories into train.bin / val.bin (uint16) and meta.json."""


import argparse
import json
from pathlib import Path

import numpy as np
from datasets import Dataset, load_dataset
from tokenizers import Tokenizer

from data.train_tokenizer import DATA_DIR, EOS, batches


def write_tokens(
    ds: Dataset,
    tokenizer: Tokenizer,
    eos_id: int,
    path: Path,
) -> tuple[int, int]:
    """Writes every story and an <|eos|> after it.
    
    Args:
        ds: Dataset containing story texts.
        tokenizer: Trained tokenizer.
        eos_id: Token ids to mark the finish of story.
        path: Path to the output binary file.
    
    Returns:
        The number of tokens written.
        The total bytes in the original UTF-8 text.
    """

    n_tokens, n_bytes = 0, 0
    # Open the file for binary writing. 
    with open(path, "wb") as f:
        for texts in batches(ds):
            # Tokenize all texts in the current batch.
            encodings = tokenizer.encode_batch(texts)
            # Append EOS to each 'e' story to mark its finish.
            # Convert token ids into numpy array and concatenate them.
            ids = np.concatenate(
                [
                    np.array(e.ids + [eos_id], dtype=np.uint16) 
                    for e in encodings
                ]
            )
            # Convert token ids into raw bytes and write them to file.
            f.write(ids.tobytes())
            n_tokens += len(ids)
            n_bytes += sum(len(text.encode("utf-8")) for text in texts)

    return n_tokens, n_bytes


def main() -> None:
    """Tokenizes both splits and writes the token files and meta.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    # Load the trained tokenizer.
    tokenizer = Tokenizer.from_file(str(args.data_dir / "tokenizer.json"))
    vocab_size = tokenizer.get_vocab_size()
    assert vocab_size <= 2**16  # Every id must fit into uint16.
    eos_id = tokenizer.token_to_id(EOS)
    meta = {"vocab_size": vocab_size, "eos_id": eos_id, "dtype": "uint16"}

    # Pairs of (split name in dataset, file name prefix).
    for split, name in [("train", "train"), ("validation", "val")]:
        ds = load_dataset("roneneldan/TinyStories", split=split)
        path = args.data_dir / f"{name}.bin"
        # Tokenize all stories and write ids to a binary file.
        n_tokens, n_bytes = write_tokens(ds, tokenizer, eos_id, path)
        meta[name] = {"stories": len(ds), "tokens": n_tokens, "bytes": n_bytes}
        print(f"{name}: {n_tokens:,} tokens, {n_bytes / n_tokens:.2f} bytes/token")

    with open(args.data_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()




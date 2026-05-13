from torch.utils.data import TensorDataset, DataLoader
from collections import Counter
import torch
from preprocessing import X_test, X_train, y_test, y_train
from glove_embedding import load_glove
import numpy as np

all_words = []

for text in X_train:

    words = text.split()

    all_words.extend(words)

word_counts = Counter(all_words)

vocab = {
    "<PAD>":0,
    "<UNK>":1
}

for idx, (word, count) in enumerate(word_counts.items()):

    vocab[word] = idx + 2


def text_to_sequence(text):

    words = text.split()

    sequence = []

    for word in words:

        sequence.append(
            vocab.get(word, vocab["<UNK>"])
        )

    return sequence

X_train_seq = X_train.apply(text_to_sequence)

X_test_seq = X_test.apply(text_to_sequence)

def pad_sequence(seq, max_len):

    if len(seq) < max_len:

        seq = seq + [0] * (max_len - len(seq))

    else:

        seq = seq[:max_len]

    return seq

max_len = 30

X_train_pad = X_train_seq.apply(
    lambda x: pad_sequence(x, max_len)
)

X_test_pad = X_test_seq.apply(
    lambda x: pad_sequence(x, max_len)
)

X_train_pad = np.array(X_train_pad.tolist())

X_test_pad = np.array(X_test_pad.tolist())


X_train_tensor = torch.tensor(
    X_train_pad,
    dtype=torch.long
)

y_train_tensor = torch.tensor(
    y_train.values,
    dtype=torch.long
)

X_test_tensor = torch.tensor(
    X_test_pad,
    dtype=torch.long
)

y_test_tensor = torch.tensor(
    y_test.values,
    dtype=torch.long
)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

test_dataset = TensorDataset(
    X_test_tensor,
    y_test_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32
)

if __name__ == "__main__":
    print("Dataset prepared")

import torch
from preprocessing import preprocessing_text


def text_to_sequence(text, vocab):

    words = text.split()

    sequence = []

    for word in words:

        sequence.append(
            vocab.get(word, vocab["<UNK>"])
        )

    return sequence


def pad_sequence(seq, max_len):

    if len(seq) < max_len:

        seq = seq + [0] * (max_len - len(seq))

    else:

        seq = seq[:max_len]

    return seq


def predict(text, model, vocab, encoder):

    text = preprocessing_text(text)

    seq = text_to_sequence(text, vocab)

    padded = pad_sequence(seq, 30)

    tensor = torch.tensor(
        [padded],
        dtype=torch.long
    )

    output = model(tensor)

    pred = torch.argmax(output, dim=1)

    return encoder.inverse_transform(
        [pred.item()]
    )[0]
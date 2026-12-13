"""RuBERT representations and two small neural classifiers."""

import numpy as np
from sklearn.preprocessing import StandardScaler

MODEL_NAME = "cointegrated/rubert-tiny2"


def encode_candidates(data, model_name=MODEL_NAME, threads=2):
    """Fixed RuBERT representations of the candidate and the nearby seller turns."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = (
        AutoModel.from_pretrained(model_name, add_pooling_layer=False).to(device).eval()
    )
    local_contexts, seller_contexts = data.contexts[0], data.contexts[2]
    vertical_prefix = {
        "Goods": "товар",
        "Transport": "транспорт",
        "Realty": "недвижимость",
        "Services": "услуги",
    }
    vert_ids = {
        key: tokenizer.encode(value, add_special_tokens=False)
        for key, value in vertical_prefix.items()
    }
    texts = []
    for i, marked in enumerate(local_contexts):
        before, _, after = marked.partition("__price__")
        prev_seller, _, rest = seller_contexts[i].partition("__buyer__")
        _, _, next_seller = rest.rpartition("__seller__")
        shape = "".join(
            "#" if char.isdigit() else char for char in data.spans[i][-1].lower()
        )
        texts.append(
            (before[-100:], after[:100], prev_seller[:66], next_seller[:66], shape)
        )
    columns = list(zip(*texts))
    ids = []
    for column in columns:
        ids.append(
            tokenizer(list(column), add_special_tokens=False, verbose=False).input_ids
        )
    seq_to_index = {}
    sequences = []
    positions = []
    inverse = []
    cls, sep, mask = (
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
        tokenizer.mask_token_id,
    )
    for i, (before, after, prev, nxt, shape) in enumerate(zip(*ids)):
        # Keep the offer in the middle even if the original message is very long.
        prefix = (
            [cls] + vert_ids[data.categories[i, 0]] + prev[:7] + [sep] + before[-13:]
        )
        seq = tuple(prefix + [mask] + shape[:7] + after[:13] + [sep] + nxt[:8] + [sep])
        index = seq_to_index.get(seq)
        if index is None:
            index = len(sequences)
            seq_to_index[seq] = index
            sequences.append(seq)
            positions.append(len(prefix))
        inverse.append(index)

    width = encoder.config.hidden_size
    vectors = np.zeros((len(sequences), 2 * width), dtype=np.float32)
    order = np.argsort([len(seq) for seq in sequences], kind="stable")
    batch_size = 192 if device.type == "cuda" else 96
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            ix = order[start : start + batch_size]
            inputs = tokenizer.pad(
                {"input_ids": [list(sequences[i]) for i in ix]},
                padding=True,
                return_tensors="pt",
            ).to(device)
            hidden = encoder(**inputs).last_hidden_state
            mask_hidden = hidden[
                torch.arange(len(ix), device=device),
                torch.tensor([positions[i] for i in ix], device=device),
            ]
            cls_hidden = hidden[:, 0]
            vectors[ix] = torch.cat((mask_hidden, cls_hidden), dim=1).cpu().numpy()
            if start and start % (batch_size * 80) == 0:
                print(f"RuBERT: {start:,} / {len(order):,}", flush=True)
    return vectors[np.asarray(inverse)]


def head_predictions(vectors, features, labels, train_mask, threads=2, seed=201):
    """Train a small neural classifier while keeping the language model frozen."""
    import torch
    from torch import nn

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    columns = np.column_stack((vectors, features))
    scaler = StandardScaler()
    scaler.fit(columns[train_mask])
    arr = scaler.transform(columns).clip(-8, 8).astype(np.float32)
    content = torch.as_tensor(arr, device=device)
    target = torch.as_tensor(labels.astype(np.float32), device=device)
    train = np.flatnonzero(train_mask)

    model = nn.Sequential(
        nn.Dropout(0.10),
        nn.Linear(arr.shape[1], 192),
        nn.LayerNorm(192),
        nn.GELU(),
        nn.Dropout(0.30),
        nn.Linear(192, 64),
        nn.GELU(),
        nn.Dropout(0.20),
        nn.Linear(64, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.025)
    criterion = nn.BCEWithLogitsLoss()
    predictions = []
    for epoch in range(12):
        model.train()
        for ids in np.array_split(
            rng.permutation(train), int(np.ceil(len(train) / 256))
        ):
            optimizer.zero_grad(set_to_none=True)
            logits = model(content[ids]).squeeze(1)
            loss = criterion(logits, target[ids])
            loss.backward()
            optimizer.step()
        if epoch in (5, 8, 11):
            model.eval()
            with torch.inference_mode():
                scores = torch.cat(
                    [model(x).squeeze(1).sigmoid() for x in content.split(1024)]
                )
                predictions.append(scores.cpu().numpy())
    return np.mean(predictions, axis=0)


def fit_neural(vectors, features, labels, training_rows, threads=2):
    predictions = [
        head_predictions(vectors, features, labels, training_rows, threads, seed)
        for seed in (261, 433)
    ]
    return np.mean(predictions, axis=0)

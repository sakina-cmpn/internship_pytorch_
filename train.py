# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import ToyTranslationDataset, build_vocab
from model import Transformer
from tqdm import tqdm
from dataset import build_vocab
src_texts = ["i like cats", "you like dogs", "she loves music", "we play football"]
tgt_texts = ["mi likeay catsay", "youay likeay dogsay", "eshay oveslay musicay", "weay ayplay ootballfay"]

src_vocab = build_vocab(src_texts)
tgt_vocab = build_vocab(tgt_texts)

model = Transformer(len(src_vocab), len(tgt_vocab)).to(device)

inv_tgt_vocab = {v: k for k, v in tgt_vocab.items()}

dataset = ToyTranslationDataset(src_texts, tgt_texts, src_vocab, tgt_vocab, max_len=10)
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# ---- Model ----
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Transformer(len(src_vocab), len(tgt_vocab)).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab["<pad>"])
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ---- Training ----
EPOCHS = 20
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for src, tgt in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        src, tgt = src.to(device), tgt.to(device)
        tgt_inp = tgt[:, :-1]
        tgt_out = tgt[:, 1:]

        optimizer.zero_grad()
        logits, _ = model(src, tgt_inp)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.4f}")

torch.save(model.state_dict(), "transformer_toy.pth")
print("✅ Training finished. Model saved.")

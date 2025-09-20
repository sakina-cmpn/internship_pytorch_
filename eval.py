# eval.py
import torch
from dataset import ToyTranslationDataset, build_vocab
from model import Transformer
from sacrebleu import corpus_bleu

# ---- Same toy dataset ----
src_texts = ["i like cats", "you like dogs", "she loves music", "we play football"]
tgt_texts = ["mi likeay catsay", "youay likeay dogsay", "eshay oveslay musicay", "weay ayplay ootballfay"]

src_vocab = build_vocab(src_texts)
tgt_vocab = build_vocab(tgt_texts)
inv_tgt_vocab = {v: k for k, v in tgt_vocab.items()}

# ---- Model ----
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Transformer(len(src_vocab), len(tgt_vocab)).to(device)
model.load_state_dict(torch.load("transformer_toy.pth", map_location=device))
model.eval()

def greedy_decode(src, max_len=10):
    src = torch.tensor([src]).to(device)
    tgt = torch.tensor([[tgt_vocab["<bos>"]]]).to(device)

    for _ in range(max_len):
        logits, _ = model(src, tgt)
        next_token = logits[:, -1, :].argmax(dim=-1)
        tgt = torch.cat([tgt, next_token.unsqueeze(1)], dim=1)
        if next_token.item() == tgt_vocab["<eos>"]:
            break
    return [inv_tgt_vocab[i.item()] for i in tgt[0]]

# ---- Evaluation ----
refs, hyps = [], []
for s, t in zip(src_texts, tgt_texts):
    src_ids = [src_vocab.get(tok, src_vocab["<unk>"]) for tok in s.split()]
    pred = greedy_decode(src_ids)
    pred_text = " ".join(pred[1:-1])  # remove <bos>, <eos>
    print(f"SRC: {s}")
    print(f"PRED: {pred_text}")
    print(f"GT: {t}\n")
    hyps.append(pred_text)
    refs.append([t])

print("Corpus BLEU:", corpus_bleu(hyps, refs).score)

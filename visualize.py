# visualize.py
import torch
import matplotlib.pyplot as plt
from dataset import build_vocab
from model import Transformer

# ---- Same toy dataset ----
src_texts = ["i like cats"]
tgt_texts = ["mi likeay catsay"]

src_vocab = build_vocab(src_texts)
tgt_vocab = build_vocab(tgt_texts)
inv_tgt_vocab = {v: k for k, v in tgt_vocab.items()}
src_vocab_size = 15
tgt_vocab_size = 15
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Transformer(src_vocab_size, tgt_vocab_size).to(device)
state_dict = torch.load("transformer_toy.pth", map_location=device)
model.load_state_dict(state_dict)

#device = "cuda" if torch.cuda.is_available() else "cpu"
#model.load_state_dict(torch.load("transformer_toy.pth", map_location=device))
#model.load_state_dict(state_dict, strict=False)
model.eval()

src = torch.tensor([[src_vocab[tok] for tok in src_texts[0].split()]]).to(device)
tgt = torch.tensor([[tgt_vocab["<bos>"], tgt_vocab["mi"], tgt_vocab["<eos>"]]]).to(device)

# forward pass to extract attention maps
with torch.no_grad():
    _, attns = model(src, tgt)

for i, attn in enumerate(attns):
    plt.imshow(attn[0][0].cpu().numpy(), cmap="viridis")
    plt.colorbar()
    plt.title(f"Decoder Layer {i+1} - Head 1")
    plt.savefig(f"attention_layer{i+1}_head1.png")
    plt.close()

print("✅ Saved attention heatmaps.")

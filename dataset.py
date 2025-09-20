# dataset.py
import torch
from torch.utils.data import Dataset, DataLoader
import spacy

class ToyTranslationDataset(Dataset):
    def __init__(self, src_texts, tgt_texts, src_vocab, tgt_vocab, max_len=20):
        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.src_texts)

    def __getitem__(self, idx):
        src = self.encode(self.src_texts[idx], self.src_vocab)
        tgt = self.encode(self.tgt_texts[idx], self.tgt_vocab)
        return torch.tensor(src), torch.tensor(tgt)

    def encode(self, text, vocab):
        tokens = text.lower().split()
        ids = [vocab.get(tok, vocab["<unk>"]) for tok in tokens]
        ids = [vocab["<bos>"]] + ids + [vocab["<eos>"]]
        if len(ids) < self.max_len:
            ids += [vocab["<pad>"]] * (self.max_len - len(ids))
        return ids[:self.max_len]

def build_vocab(texts, specials=["<pad>", "<bos>", "<eos>", "<unk>"]):
    vocab = {tok: i for i, tok in enumerate(specials)}
    idx = len(vocab)
    for sent in texts:
        for tok in sent.lower().split():
            if tok not in vocab:
                vocab[tok] = idx
                idx += 1
    return vocab

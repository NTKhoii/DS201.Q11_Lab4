# Dán code của file vocab.py vào đây
import json
import re
import torch

class Vocab:
    def __init__(self, path, src_language, tgt_language):
        self.src_language = src_language
        self.tgt_language = tgt_language

        src_words = set()
        tgt_words = set()

        data = json.load(open(path, "r", encoding="utf-8"))   
        for item in data:
            src_sentence = self.preprocess_sentence(item[src_language])
            tgt_sentence = self.preprocess_sentence(item[tgt_language])

            src_words.update(src_sentence.split())
            tgt_words.update(tgt_sentence.split())

        self.bos = "<bos>"
        self.eos = "<eos>"
        self.pad = "<pad>"
        self.unk = "<unk>"

        self.specials = [self.pad, self.bos, self.eos, self.unk]

        self.pad_idx = 0
        self.bos_idx = 1
        self.eos_idx = 2
        self.unk_idx = 3

        src_tokens = self.specials + sorted(src_words)
        self.src_w2i = {w: i for i, w in enumerate(src_tokens)}
        self.src_i2w = {i: w for w, i in self.src_w2i.items()}

        tgt_tokens = self.specials + sorted(tgt_words)
        self.tgt_w2i = {w: i for i, w in enumerate(tgt_tokens)}
        self.tgt_i2w = {i: w for w, i in self.tgt_w2i.items()}

    def preprocess_sentence(self, sentence):
        sentence = sentence.lower()
        sentence = re.sub(r"([^\w\sÀ-ỹà-ỹ])", r" \1 ", sentence)
        sentence = re.sub(r"\s+", " ", sentence).strip()
        return sentence
    
    def encode_sentence(self, sentence, language):
        tokens = self.preprocess_sentence(sentence).split()
        w2i = self.src_w2i if language == self.src_language else self.tgt_w2i
        vec = [w2i.get(tok, w2i[self.unk]) for tok in tokens]
        vec = [w2i[self.bos]] + vec + [w2i[self.eos]]
        vec = torch.tensor(vec, dtype=torch.long)

        return vec
    
    def decode_sentence(self, ids, language):
        ids = ids.tolist()
        i2w = self.src_i2w if language == self.src_language else self.tgt_i2w
        
        tokens = []
        for idx in ids:
            w = i2w.get(int(idx), self.unk)
            if w == self.eos:
                break
            if w in self.specials:
                continue
            tokens.append(w)

        return " ".join(tokens)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class LuongDotAttention(nn.Module):
    def forward(self, dec_state, enc_outputs, src_mask):
        # dec_state: [B, H], enc_outputs: [B, S, H]
        scores = torch.bmm(enc_outputs, dec_state.unsqueeze(2)).squeeze(2) 
        scores = scores.masked_fill(src_mask, float("-inf"))
        attn_w = F.softmax(scores, dim=-1) 
        context = torch.bmm(attn_w.unsqueeze(1), enc_outputs).squeeze(1)  
        return context, attn_w

class Encoder(nn.Module):
    def __init__(self, input_dim, hid_dim=256, num_layers=3, dropout=0.1, pad_idx=0):
        super().__init__()
        self.hid_dim = hid_dim
        self.num_layers = num_layers
        self.embedding = nn.Embedding(input_dim, hid_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(hid_dim, hid_dim, num_layers, batch_first=True, 
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.out_proj = nn.Linear(2 * hid_dim, hid_dim, bias=False)

    def forward(self, src, src_lengths):
        emb = self.dropout(self.embedding(src)) 
        packed = pack_padded_sequence(emb, src_lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h, c) = self.lstm(packed)
        outputs_2h, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src.size(1)) 
        outputs = self.out_proj(outputs_2h)  
        return outputs, (h, c)

class Decoder(nn.Module):
    def __init__(self, output_dim, hid_dim=256, num_layers=3, dropout=0.1, pad_idx=0):
        super().__init__()
        self.output_dim, self.hid_dim, self.num_layers = output_dim, hid_dim, num_layers
        self.embedding = nn.Embedding(output_dim, hid_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.attn = LuongDotAttention()
        self.lstm = nn.LSTM(hid_dim * 2, hid_dim, num_layers, batch_first=True, 
                            dropout=dropout if num_layers > 1 else 0.0)
        self.W_c = nn.Linear(hid_dim * 2, hid_dim)  
        self.fc = nn.Linear(hid_dim, output_dim)

    def forward(self, input, hidden, cell, encoder_outputs, src_mask, prev_attn_out=None):
        B = input.size(0)
        emb = self.dropout(self.embedding(input)) 
        if prev_attn_out is None:
            prev_attn_out = emb.new_zeros((B, self.hid_dim))
        
        lstm_in = torch.cat([emb, prev_attn_out], dim=-1).unsqueeze(1)  
        out, (hidden, cell) = self.lstm(lstm_in, (hidden, cell))
        h_t = out.squeeze(1) 
        context, attn_w = self.attn(h_t, encoder_outputs, src_mask)  
        attn_out = torch.tanh(self.W_c(torch.cat([context, h_t], dim=-1)))  
        logits = self.fc(attn_out)
        return logits, hidden, cell, attn_out, attn_w

class Seq2SeqLuong(nn.Module):
    def __init__(self, vocab, hid_dim=256, num_layers=3, dropout=0.1, pad_idx=0):
        super().__init__()
        self.vocab, self.pad_idx = vocab, pad_idx
        self.encoder = Encoder(len(vocab.src_w2i), hid_dim, num_layers, dropout, pad_idx)
        self.decoder = Decoder(len(vocab.tgt_w2i), hid_dim, num_layers, dropout, pad_idx)
        self.enc_to_dec_h = nn.Linear(2 * hid_dim, hid_dim)
        self.enc_to_dec_c = nn.Linear(2 * hid_dim, hid_dim)

    def _init_decoder_state(self, enc_state):
        h, c = enc_state  
        L, B, H = self.encoder.num_layers, h.size(1), self.encoder.hid_dim
        h = h.view(L, 2, B, H) 
        c = c.view(L, 2, B, H)
        h_cat = torch.cat([h[:, 0], h[:, 1]], dim=-1) 
        c_cat = torch.cat([c[:, 0], c[:, 1]], dim=-1)  
        return torch.tanh(self.enc_to_dec_h(h_cat)).contiguous(), torch.tanh(self.enc_to_dec_c(c_cat)).contiguous()

    def forward(self, src, src_lengths, tgt, teacher_forcing=True):
        B, T = src.size(0), tgt.size(1)
        outputs = torch.zeros(B, T, self.decoder.output_dim, device=src.device)
        encoder_outputs, enc_state = self.encoder(src, src_lengths) 
        hidden, cell = self._init_decoder_state(enc_state)
        src_mask = (src == self.pad_idx)  
        input, prev_attn_out = tgt[:, 0], None
        for t in range(1, T):
            logits, hidden, cell, prev_attn_out, _ = self.decoder(input, hidden, cell, encoder_outputs, src_mask, prev_attn_out)
            outputs[:, t, :] = logits
            input = tgt[:, t] if teacher_forcing else logits.argmax(1)
        return outputs

    @torch.no_grad()
    def predict(self, src, src_lengths):
        self.eval()
        B = src.size(0)
        encoder_outputs, enc_state = self.encoder(src, src_lengths)
        hidden, cell = self._init_decoder_state(enc_state)
        src_mask = (src == self.pad_idx)
        input = torch.full((B,), self.vocab.bos_idx, dtype=torch.long, device=src.device)
        preds, finished, prev_attn_out = [], torch.zeros(B, dtype=torch.bool, device=src.device), None
        for _ in range(50):
            logits, hidden, cell, prev_attn_out, _ = self.decoder(input, hidden, cell, encoder_outputs, src_mask, prev_attn_out)
            top1 = logits.argmax(dim=-1)
            preds.append(top1.unsqueeze(1))
            finished |= (top1 == self.vocab.eos_idx)
            if finished.all(): break
            input = top1
        return torch.cat(preds, dim=1)

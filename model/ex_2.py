import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim=256):
        super().__init__()
        self.W_h = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_s = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, encoder_outputs, dec_state, src_key_padding_mask):
        scores = self.v(torch.tanh(self.W_h(encoder_outputs) + self.W_s(dec_state).unsqueeze(1))).squeeze(-1)
        scores = scores.masked_fill(src_key_padding_mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)  # [B, SrcLen]
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)  # [B, EncDim]
        return context, attn_weights


class Encoder(nn.Module):
    def __init__(self, input_dim, hid_dim=256, num_layers=3, dropout=0.1, bidirectional=True, pad_idx=0):
        super().__init__()
        self.hid_dim = hid_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.embedding = nn.Embedding(input_dim, hid_dim, padding_idx=pad_idx)

        self.lstm = nn.LSTM(
            input_size=hid_dim,
            hidden_size=hid_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lengths):
        embedded = self.dropout(self.embedding(src))

        packed = pack_padded_sequence(
            embedded, src_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_outputs, (hidden, cell) = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True, total_length=src.size(1))

        return outputs, (hidden, cell)


class Decoder(nn.Module):
    def __init__(self, output_dim, hid_dim=256, num_layers=3, dropout=0.1, enc_dim=512, pad_idx=0):
        super().__init__()
        self.output_dim = output_dim
        self.hid_dim = hid_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(output_dim, hid_dim, padding_idx=pad_idx)

        self.attn = BahdanauAttention(enc_dim=enc_dim, dec_dim=hid_dim, attn_dim=hid_dim)

        self.lstm = nn.LSTM(
            input_size=hid_dim + enc_dim,
            hidden_size=hid_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc = nn.Linear(hid_dim + enc_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, cell, encoder_outputs, src_key_padding_mask):
        input = input.unsqueeze(1)  
        embedded = self.dropout(self.embedding(input)).squeeze(1)  

        dec_state = hidden[-1] 
        context, attn_w = self.attn(encoder_outputs, dec_state, src_key_padding_mask) 

        lstm_in = torch.cat([embedded, context], dim=-1).unsqueeze(1) 
        output, (hidden, cell) = self.lstm(lstm_in, (hidden, cell))  

        output = output.squeeze(1) 
        prediction = self.fc(torch.cat([output, context], dim=-1))

        return prediction, hidden, cell, attn_w


class Seq2SeqBahdanau(nn.Module):
    def __init__(self, vocab, hid_dim=256, num_layers=3, dropout=0.1, pad_idx=0):
        super().__init__()
        self.vocab = vocab
        self.pad_idx = pad_idx

        self.encoder = Encoder(
            input_dim=len(vocab.src_w2i),
            hid_dim=hid_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=True,
            pad_idx=pad_idx,
        )

        enc_dim = hid_dim * 2

        self.decoder = Decoder(
            output_dim=len(vocab.tgt_w2i),
            enc_dim=enc_dim,
            hid_dim=hid_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
        )

        self.enc_to_dec_h = nn.Linear(enc_dim, hid_dim)
        self.enc_to_dec_c = nn.Linear(enc_dim, hid_dim)

    def _init_decoder_state(self, hidden, cell):
        if self.encoder.bidirectional:
            L = self.encoder.num_layers
            B = hidden.size(1)
            H = self.encoder.hid_dim

            hidden = hidden.view(L, 2, B, H)  # [L,2,B,H]
            cell   = cell.view(L, 2, B, H)

            hidden_cat = torch.cat([hidden[:, 0], hidden[:, 1]], dim=-1)
            cell_cat   = torch.cat([cell[:, 0], cell[:, 1]], dim=-1)

            dec_hidden = torch.tanh(self.enc_to_dec_h(hidden_cat))
            dec_cell   = torch.tanh(self.enc_to_dec_c(cell_cat))
            return dec_hidden.contiguous(), dec_cell.contiguous()
        else:
            return hidden.contiguous(), cell.contiguous()

    def forward(self, src, src_lengths, tgt, teacher_forcing=True):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size, device=src.device)

        encoder_outputs, (hidden, cell) = self.encoder(src, src_lengths)
        hidden, cell = self._init_decoder_state(hidden, cell)

        src_key_padding_mask = (src == self.pad_idx)  

        input = tgt[:, 0]  # BOS

        for t in range(1, tgt_len):
            output, hidden, cell, _ = self.decoder(
                input, hidden, cell, encoder_outputs, src_key_padding_mask
            )
            outputs[:, t, :] = output

            top1 = output.argmax(dim=1)
            input = tgt[:, t] if teacher_forcing else top1

        return outputs

    @torch.no_grad()
    def predict(self, src, src_lengths):
        self.eval()

        batch_size = src.size(0)
        encoder_outputs, (hidden, cell) = self.encoder(src, src_lengths)
        hidden, cell = self._init_decoder_state(hidden, cell)

        src_key_padding_mask = (src == self.pad_idx)

        input = torch.full(
            (batch_size,),
            self.vocab.bos_idx,
            dtype=torch.long,
            device=src.device
        )

        preds = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)
        MAX_LEN = 50
        for _ in range(MAX_LEN):
            output, hidden, cell, _ = self.decoder(
                input, hidden, cell, encoder_outputs, src_key_padding_mask
            )
            top1 = output.argmax(dim=-1)

            preds.append(top1.unsqueeze(1))
            finished |= (top1 == self.vocab.eos_idx)
            if finished.all():
                break
            input = top1

        return torch.cat(preds, dim=1)

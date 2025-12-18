import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import os
class Encoder(nn.Module):
    def __init__(self, input_dim, hid_dim=256, num_layers=3, dropout=0.1):
        super().__init__()

        self.embedding = nn.Embedding(input_dim, hid_dim, padding_idx=0)

        self.lstm = nn.LSTM(
            input_size=hid_dim,
            hidden_size=hid_dim,
            num_layers=num_layers,
            batch_first=True,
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
        outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True)

        return outputs, (hidden, cell)
    
class Decoder(nn.Module):
    def __init__(self, output_dim, hid_dim=256, num_layers=3, dropout=0.1):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, hid_dim, padding_idx=0)

        self.lstm = nn.LSTM(
            input_size=hid_dim,
            hidden_size=hid_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc = nn.Linear(hid_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, cell):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))

        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        prediction = self.fc(output.squeeze(1))
        
        return prediction, hidden, cell
    
class Seq2Seq(nn.Module):
    def __init__(self, vocab):
        super().__init__()

        self.encoder = Encoder(
            input_dim=len(vocab.src_w2i),
            hid_dim=256,
            num_layers=3,
            dropout=0.1
        )
        self.decoder = Decoder(
            output_dim=len(vocab.tgt_w2i),
            hid_dim=256,
            num_layers=3,
            dropout=0.1
        )
        self.vocab = vocab

    def forward(self, src, src_lengths, tgt, teacher_forcing=True):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size, device=src.device)
        
        #encoder
        _, (hidden, cell) = self.encoder(src, src_lengths)
        input = tgt[:, 0]

        for t in range(1, tgt_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[:, t, :] = output
            top1 = output.argmax(dim=1)
            if teacher_forcing:
                input = tgt[:, t]
            else:
                input = top1

        return outputs
    
    @torch.no_grad()
    def predict(self, src, src_lengths):
        self.eval()

        batch_size = src.size(0)

        _, (hidden, cell) = self.encoder(src, src_lengths)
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
            output, hidden, cell = self.decoder(input, hidden, cell)
            top1 = output.argmax(dim=-1)

            preds.append(top1.unsqueeze(1))
            finished |= (top1 == self.vocab.eos_idx)

            if finished.all():
                break

            input = top1
        
        pred_ids = torch.cat(preds, dim=1)
        return pred_ids

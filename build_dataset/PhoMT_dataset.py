# Dán code của file PhoMT_dataset.py vào đây
import json
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import os
from build_dataset.vocab import Vocab

def collate_fn(batch):
    vi_seqs = [item["vietnamese"] for item in batch]
    en_seqs = [item["english"] for item in batch]

    vi_padded = pad_sequence(vi_seqs, batch_first=True, padding_value=0)
    en_padded = pad_sequence(en_seqs, batch_first=True, padding_value=0)

    vi_lengths = torch.tensor([len(seq) for seq in vi_seqs], dtype=torch.long)
    en_lengths = torch.tensor([len(seq) for seq in en_seqs], dtype=torch.long)

    return {
        "vietnamese": vi_padded,  
        "english": en_padded,     
        "vi_lengths": vi_lengths,
        "en_lengths": en_lengths,
    }


class PhoMT_Dataset(Dataset):
    def __init__(self, path, vocab):
        super().__init__()

        self.vocab = vocab
        # 1. Kiểm tra file có tồn tại không trước khi mở
        if not os.path.exists(path):
            raise FileNotFoundError(f"Không tìm thấy file tại: {path}")

        # 2. Mở file an toàn bằng 'with'
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
        except json.JSONDecodeError:
            # Phòng trường hợp file là định dạng JSONL (mỗi dòng là 1 object)
            with open(path, "r", encoding="utf-8") as f:
                self.data = [json.loads(line) for line in f]
        
        print(f"Đã tải thành công {len(self.data)} mẫu từ {path}")

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]

        vi_sentence = item["vietnamese"]
        en_sentence = item["english"]

        vi_ids = self.vocab.encode_sentence(vi_sentence, "vietnamese")
        en_ids = self.vocab.encode_sentence(en_sentence, "english")

        return {
            "vietnamese": vi_ids,
            "english": en_ids
        }

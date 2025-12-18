import os
import yaml
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import evaluate

# Import các thành phần nội bộ
from build_dataset.vocab import Vocab
from build_dataset.PhoMT_dataset import PhoMT_Dataset, collate_fn
from model.ex_1 import Seq2Seq
from model.ex_2 import Seq2SeqBahdanau
from model.ex_3 import Seq2SeqLuong
from utils.logger import Logger

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to config yaml file")
    return parser.parse_args()

def build_model(cfg, vocab):
    name = cfg["model"]["name"].lower()
    # Khởi tạo đúng Class dựa trên tên trong file config
    if name == "seq2seq": 
        return Seq2Seq(vocab)
    elif name == "seq2seqbahdanau": 
        return Seq2SeqBahdanau(vocab)
    elif name == "seq2seqluong": 
        return Seq2SeqLuong(vocab)
    else:
        raise ValueError(f"Model {name} không được hỗ trợ. Kiểm tra lại file config!")

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="[Train]", leave=False):
        src, tgt = batch["english"].to(device), batch["vietnamese"].to(device)
        src_len = batch["en_lengths"].to(device)
        
        optimizer.zero_grad()
        # Forward pass (dùng teacher forcing)
        outputs = model(src, src_len, tgt, teacher_forcing=True)
        
        # Tính loss (bỏ qua token đầu tiên <bos>)
        output_dim = outputs.shape[-1]
        loss = criterion(outputs[:, 1:].reshape(-1, output_dim), tgt[:, 1:].reshape(-1))
        
        loss.backward()
        # Clip gradient để tránh nổ gradient (giúp model ổn định hơn)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    return total_loss / len(loader)

@torch.no_grad()
def eval_epoch(model, loader, criterion, device, rouge):
    model.eval()
    total_loss, preds, refs = 0.0, [], []
    
    for batch in tqdm(loader, desc="[Eval]", leave=False):
        src, tgt = batch["english"].to(device), batch["vietnamese"].to(device)
        src_len = batch["en_lengths"].to(device)
        
        # 1. Tính Loss với Teacher Forcing
        outputs = model(src, src_len, tgt, teacher_forcing=True)
        output_dim = outputs.shape[-1]
        total_loss += criterion(outputs[:, 1:].reshape(-1, output_dim), tgt[:, 1:].reshape(-1)).item()
        
        # 2. Dự đoán với Predict (Greedy Search) để tính ROUGE
        pred_ids = model.predict(src, src_len)
        
        # Giải mã kết quả
        for i in range(tgt.size(0)):
            p_str = model.vocab.decode_sentence(pred_ids[i], "vietnamese")
            r_str = model.vocab.decode_sentence(tgt[i], "vietnamese")
            preds.append(p_str)
            refs.append(r_str)
            
    scores = rouge.compute(predictions=preds, references=refs)
    return total_loss / len(loader), scores["rougeL"]

def main():
    args = get_args()
    with open(args.config, "r") as f: 
        cfg = yaml.safe_load(f)
    
    # Thiết lập môi trường
    os.makedirs("checkpoints", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rouge = evaluate.load("rouge")
    logger = Logger(cfg["model"]["name"])
    
    # Load dữ liệu
    vocab = Vocab(cfg["data"]["train"], cfg["data"]["src_lang"], cfg["data"]["tgt_lang"])
    train_dataset = PhoMT_Dataset(cfg["data"]["train"], vocab)
    dev_dataset = PhoMT_Dataset(cfg["data"]["dev"], vocab)
    
    train_loader = DataLoader(train_dataset, batch_size=cfg["train"]["batch_size"], shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=cfg["train"]["batch_size"], collate_fn=collate_fn)

    # Khởi tạo model
    model = build_model(cfg, vocab).to(device)
    optimizer = optim.Adam(model.parameters(), lr=float(cfg["train"]["lr"]), weight_decay=float(cfg["train"].get("weight_decay", 0)))
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    best_rouge = 0.0
    best_loss = float('inf')
    no_improve = 0
    save_path = cfg["train"]["save_path"]

    logger.log(f"--- Bắt đầu huấn luyện {cfg['model']['name']} trên {device} ---")

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_rouge = eval_epoch(model, dev_loader, criterion, device, rouge)
        
        logger.log(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val ROUGE-L: {val_rouge:.4f}")
        logger.save_metrics(epoch, train_loss, val_loss, val_rouge)

        # LOGIC LƯU MODEL CẢI TIẾN:
        # Lưu nếu ROUGE tăng, HOẶC nếu ROUGE vẫn bằng 0 nhưng Loss giảm (giúp có file cho test.py)
        is_best = False
        if val_rouge > best_rouge and val_rouge > 0:
            best_rouge = val_rouge
            is_best = True
        elif val_rouge <= 0 and val_loss < best_loss:
            best_loss = val_loss
            is_best = True

        if is_best:
            no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "vocab": vocab
            }, save_path)
            logger.log(f" [SAVE] Đã lưu model tốt nhất tại {save_path}")
        else:
            no_improve += 1
        
        if no_improve >= cfg["train"]["patience"]:
            logger.log(f" [STOP] Dừng sớm tại epoch {epoch} do không cải thiện.")
            break

if __name__ == "__main__":
    main()

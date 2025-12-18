import os, yaml, argparse, torch, evaluate
from torch.utils.data import DataLoader
from tqdm import tqdm
from build_dataset.vocab import Vocab
from build_dataset.PhoMT_dataset import PhoMT_Dataset, collate_fn
from model.ex_1 import Seq2Seq
from model.ex_2 import Seq2SeqBahdanau
from model.ex_3 import Seq2SeqLuong

def build_model(cfg, vocab):
    name = cfg["model"]["name"].lower()
    if name == "seq2seq": return Seq2Seq(vocab)
    if name == "seq2seqbahdanau": return Seq2SeqBahdanau(vocab)
    if name == "seq2seqluong": return Seq2SeqLuong(vocab)
    raise ValueError("Unsupported model")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True)
    args = parser.parse_args()
    
    with open(args.config, "r") as f: cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    vocab = Vocab(cfg["data"]["train"], cfg["data"]["src_lang"], cfg["data"]["tgt_lang"])
    test_dataset = PhoMT_Dataset(cfg["data"]["test"], vocab)
    loader = DataLoader(test_dataset, batch_size=cfg["train"]["batch_size"], collate_fn=collate_fn)
    
    model = build_model(cfg, vocab).to(device)
    
    # SỬA LỖI TẠI ĐÂY: Thêm weights_only=False
    ckpt = torch.load(cfg["train"]["save_path"], map_location=device, weights_only=False)
    
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    
    rouge = evaluate.load("rouge")
    preds, refs = [], []
    
    for batch in tqdm(loader, desc="Testing"):
        src, tgt = batch["english"].to(device), batch["vietnamese"].to(device)
        pred_ids = model.predict(src, batch["en_lengths"].to(device))
        for i in range(tgt.size(0)):
            preds.append(vocab.decode_sentence(pred_ids[i], "vietnamese"))
            refs.append(vocab.decode_sentence(tgt[i], "vietnamese"))
            
    results = rouge.compute(predictions=preds, references=refs)
    print(f"\n FINAL TEST RESULTS for {cfg['model']['name']}:")
    for k, v in results.items(): print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()

import os
import csv

class Logger:
    def __init__(self, model_name):
        self.log_dir = os.path.join("runs", model_name)
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_path = os.path.join(self.log_dir, f"{model_name}.log")
        self.csv_path = os.path.join(self.log_dir, f"{model_name}_metrics.csv")
        
        # Tạo file CSV nếu chưa có
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "dev_loss", "dev_rouge"])

    def log(self, message):
        print(message)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")

    def save_metrics(self, epoch, train_loss, dev_loss, dev_rouge):
        with open(self.csv_path, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, dev_loss, dev_rouge])

import sys
import os
import json
from ultralytics import YOLO
from huggingface_hub import snapshot_download, list_repo_tree, hf_hub_download

STATUS_FILE = "status.json"
LOG_FILE = "train.log"

# Redirect stdout to both terminal and file
class Logger(object):
    def __init__(self):
        self.terminal = sys.stdout
        self.log = open(LOG_FILE, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger()
sys.stderr = sys.stdout

def update_status(status, epoch=0, total_epochs=0, log_msg=None):
    progress = f"{(epoch / total_epochs * 100):.1f}%" if total_epochs > 0 else "0%"
    data = {
        "status": status,
        "epoch": epoch,
        "total_epochs": total_epochs,
        "progress": progress,
        "last_log": log_msg
    }
    with open(STATUS_FILE, "w") as f:
        json.dump(data, f)
    
    if log_msg:
        with open("train.log", "a") as f:
            f.write(f"{log_msg}\n")

def on_train_epoch_end(trainer):
    # Callback to update status.json after each epoch
    epoch = trainer.epoch + 1
    total = trainer.args.epochs
    log_msg = f"Epoch {epoch}/{total} completed. Loss: {trainer.loss.item():.4f}"
    update_status("training", epoch, total, log_msg)

def setup_dataset():
    repo_id = "jhboyo/ppe-dataset"
    backend_dir = os.path.abspath(os.path.dirname(__file__))
    local_dir = os.path.join(backend_dir, "ppe-dataset")
    
    update_status("downloading", log_msg=f"Starting dataset download from {repo_id}...")
    print(f"Syncing dataset {repo_id}...")
    
    try:
        snapshot_download(
            repo_id=repo_id, 
            repo_type="dataset", 
            local_dir=local_dir,
            local_dir_use_symlinks=False
        )
        update_status("downloading", log_msg="Download successful. Verifying files...")
    except Exception as e:
        print(f"Sync failed: {e}")
        update_status("error", log_msg=f"Download failed: {str(e)[:100]}")
        return

    # Create data.yaml content

    # Create data.yaml content
    yaml_lines = [
        f"path: {os.path.abspath(local_dir)}",
        "train: train/images",
        "val: val/images"
    ]
    
    if os.path.exists(os.path.join(local_dir, "test", "images")):
        yaml_lines.append("test: test/images")
    
    yaml_lines.extend([
        "",
        "nc: 3",
        "names:",
        "  0: helmet",
        "  1: head",
        "  2: vest"
    ])
    
    yaml_path = os.path.join(backend_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write("\n".join(yaml_lines))
    print(f"Created data.yaml at {yaml_path}")
    print("data.yaml created.")

def train_model():
    # Verify dataset integrity
    backend_dir = os.path.abspath(os.path.dirname(__file__))
    local_dir = os.path.join(backend_dir, "ppe-dataset")
    required_splits = ["train", "val"]
    optional_splits = ["test"]
    
    for split in required_splits:
        img_path = os.path.join(local_dir, split, "images")
        print(f"Checking for {split} split at: {img_path}")
        if not os.path.exists(img_path):
            print(f"Error: Missing required split {split} at {img_path}")
            update_status(f"error: missing {split}")
            return

    # Check for optional splits
    for split in optional_splits:
        img_path = os.path.join(local_dir, split, "images")
        if not os.path.exists(img_path):
            print(f"Note: Optional split {split} not found at {img_path}")
    
    # Check for existing checkpoints
    model_dir = "runs/detect/ppe_monitoring"
    last_checkpoint = os.path.join(model_dir, "weights", "last.pt")
    best_model = os.path.join(model_dir, "weights", "best.pt")
    
    epochs = 10 
    
    if os.path.exists(best_model) and not os.path.exists(last_checkpoint):
        print("Training already complete.")
        update_status("complete", epochs, epochs)
        return

    if os.path.exists(last_checkpoint):
        print("Resuming training from last checkpoint...")
        model = YOLO(last_checkpoint)
        resume = True
    else:
        print("Starting fresh training...")
        model = YOLO("yolov8n.pt")
        resume = False
    
    update_status("training", 0, epochs)
    
    # Add callback for status updates
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    
    try:
        results = model.train(
            data="data.yaml",
            epochs=epochs,
            imgsz=640,
            batch=16,
            name="ppe_monitoring",
            resume=resume,
            exist_ok=True
        )
        update_status("complete", epochs, epochs)
        print("Training complete.")
        return results
    except Exception as e:
        print(f"Training failed: {e}")
        update_status(f"error: {str(e)[:50]}")
        raise

if __name__ == "__main__":
    setup_dataset()
    train_model()

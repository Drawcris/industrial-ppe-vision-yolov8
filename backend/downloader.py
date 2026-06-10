import os
import json
from datasets import load_dataset
from PIL import Image

STATUS_FILE = "status.json"

def update_status(status, epoch=0, total_epochs=0):
    progress = f"{(epoch / total_epochs * 100):.1f}%" if total_epochs > 0 else "0%"
    data = {
        "status": status,
        "epoch": epoch,
        "total_epochs": total_epochs,
        "progress": progress
    }
    with open(STATUS_FILE, "w") as f:
        json.dump(data, f)

def setup_dataset_via_datasets():
    local_dir = "ppe-dataset"
    if os.path.exists(os.path.join(local_dir, "train", "images")):
        print("Dataset already exists in correct format.")
        return

    update_status("downloading via datasets...")
    print("Loading dataset from Hugging Face...")
    ds = load_dataset("jhboyo/ppe-dataset")
    
    for split in ds.keys():
        print(f"Exporting split: {split}")
        img_dir = os.path.join(local_dir, split, "images")
        lbl_dir = os.path.join(local_dir, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        
        for i, item in enumerate(ds[split]):
            # Save image
            img_name = f"img_{i}.jpg"
            img_path = os.path.join(img_dir, img_name)
            item['image'].save(img_path)
            
            # Save labels
            # Note: The dataset structure might vary. 
            # If it's a YOLO format dataset on HF, it usually has 'objects' or similar.
            # Let's check the first item.
            if i == 0:
                print(f"Sample item keys: {item.keys()}")
            
            # For jhboyo/ppe-dataset, it typically has 'image' and YOLO annotations
            # Let's assume it follows the standard YOLO export if it's been prepared for it.
            # Actually, most HF datasets of this type have 'lables' or 'objects'
            # If it's already in YOLO format as files, snapshot_download SHOULD work.
            # If it's a 'Dataset' object, we need to extract labels.
            
            # UPDATE: Based on my research, this dataset on HF is a COLLECTION OF FILES.
            # snapshot_download is the right way, but maybe it needs `repo_type="dataset"`.
            pass

# Since snapshot_download was failing to get all folders, 
# I will use a more direct approach using huggingface_hub.hf_hub_download for each file 
# OR just try snapshot_download again with forced ignore patterns or similar.

# Actually, I'll use a very robust way: list all files and download them one by one if missing.
from huggingface_hub import list_repo_tree, hf_hub_download

def robust_download():
    repo_id = "jhboyo/ppe-dataset"
    local_dir = "ppe-dataset"
    update_status("syncing files...")
    
    files = list_repo_tree(repo_id, repo_type="dataset", recursive=True)
    for file in files:
        if file.type == "file":
            target_path = os.path.join(local_dir, file.path)
            if not os.path.exists(target_path):
                print(f"Downloading {file.path}...")
                hf_hub_download(
                    repo_id=repo_id,
                    filename=file.path,
                    repo_type="dataset",
                    local_dir=local_dir
                )

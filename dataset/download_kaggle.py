import os
import requests
import zipfile
from pathlib import Path

DATASET_DIR = Path("dataset")
DATASET_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = DATASET_DIR / "archive.zip"

def download_dataset():
    url = "https://www.kaggle.com/api/v1/datasets/download/sumitm004/arxiv-scientific-research-papers-dataset"
    print(f"Connecting to Kaggle: {url}...")
    headers = {"User-Agent": "Mozilla/5.0"}
    
    with requests.get(url, headers=headers, stream=True, allow_redirects=True) as r:
        r.raise_for_status()
        total_size = int(r.headers.get("content-length", 0))
        print(f"Downloading dataset archive ({total_size / (1024*1024):.2f} MB)...")
        
        downloaded = 0
        with open(ZIP_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0 and downloaded % (10 * 1024 * 1024) < 1024 * 1024:
                        print(f"Downloaded {downloaded / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB ({(downloaded/total_size)*100:.1f}%)")
                        
    print(f"Download complete: {ZIP_PATH.stat().st_size} bytes.")
    print("Extracting archive...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        for file_info in zip_ref.infolist():
            print(f"Extracting {file_info.filename} ({file_info.file_size / (1024*1024):.2f} MB)...")
            zip_ref.extract(file_info, DATASET_DIR)
    print("Extraction complete!")

if __name__ == "__main__":
    download_dataset()


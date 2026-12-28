# ==============================================================================
# Milestone 2 — Colab Stage 0: Mount Drive, Install Dependencies & Run Unit Tests
# Paste into Cell 1 of Google Colab (Runtime -> Change runtime type -> T4 GPU)
# ==============================================================================

import os
import json
from google.colab import drive

# 1. Mount Google Drive and point to existing Milestone 1 repo
drive.mount("/content/drive")
PROJECT_ROOT = "/content/drive/MyDrive/cse480_mv_project"
DATA_DIR = "/content/data"

os.makedirs(PROJECT_ROOT, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.chdir(PROJECT_ROOT)
print("Working directory:", os.getcwd())

# 2. Verify locked Milestone 1 splits exist (NEVER regenerate splits!)
SPLITS_PATH = "features/splits.json"
assert os.path.exists(SPLITS_PATH), (
    f"ERROR: {SPLITS_PATH} not found! Make sure Milestone 1 splits.json is in {PROJECT_ROOT}/features/."
)
with open(SPLITS_PATH, "r", encoding="utf-8") as fp:
    splits = json.load(fp)
print("Locked Milestone 1 splits verified:", splits["sizes"])

# 3. Install Milestone 2 dependencies
# (Uncomment the line below when pasting into a Colab notebook cell)
# !pip install -q timm segmentation-models-pytorch torchmetrics pycocotools pytest

# 4. Verify GPU availability
import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# 5. Run Milestone 1 + Milestone 2 unit tests
# !pytest -v tests/test_milestone1.py tests/test_milestone2.py

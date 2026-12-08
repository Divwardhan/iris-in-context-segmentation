import os
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


def load_nii(path):
    img = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(img)


class NIIDataset(Dataset):
    def __init__(self, root):
        self.root = root

        # Get all .nii files in the folder
        self.files = sorted([
            f for f in os.listdir(root)
            if f.endswith(".nii") or f.endswith(".nii.gz")
        ])

        if len(self.files) == 0:
            raise ValueError("No .nii files found in folder")

        print(f"Loaded {len(self.files)} NII files")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = os.path.join(self.root, self.files[idx])

        image = load_nii(file_path)

        # Normalize image
        image = (image - np.mean(image)) / (np.std(image) + 1e-8)

        image = torch.tensor(image, dtype=torch.float32)

        return image


# --------- USING THE DATASET ---------

DATASET_ROOT = "D:/python/iris/IRIS/nii_files"

dataset = NIIDataset(DATASET_ROOT)

loader = DataLoader(dataset, batch_size=1, shuffle=True)

for img in loader:
    print("Loaded image shape:", img.shape)
    break

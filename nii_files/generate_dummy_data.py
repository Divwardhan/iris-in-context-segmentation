import os
from pathlib import Path
import numpy as np
import nibabel as nib

def _write_nifti(path, data, voxel_size=(1.5, 1.5, 2.0)):
    affine = np.diag(list(voxel_size) + [1.0])
    image = nib.Nifti1Image(data.astype(np.float32), affine)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, str(path))

def generate_dummy_data():
    base_dir = Path("datasets")
    
    # 1. Generate Brain Tumor Dataset (30 samples)
    brain_dir = base_dir / "msd_brain_tumor"
    brain_img_dir = brain_dir / "imagesTr"
    brain_lbl_dir = brain_dir / "labelsTr"
    if not any(brain_img_dir.glob("*.nii.gz")):
        print("Generating dummy MSD Brain Tumor dataset...")
        for i in range(30):
            img_data = np.random.rand(16, 16, 16)
            mask_data = np.random.randint(0, 4, size=(16, 16, 16))  # 4 classes: 0, 1, 2, 3
            subject_name = f"brain_{i:03d}.nii.gz"
            _write_nifti(brain_img_dir / subject_name, img_data)
            _write_nifti(brain_lbl_dir / subject_name, mask_data)
        print(f"Generated 30 dummy brain tumor records.")
    else:
        print("MSD Brain Tumor dataset already has data.")

    # 2. Generate Spleen Dataset (40 samples)
    spleen_dir = base_dir / "msd_spleen"
    spleen_img_dir = spleen_dir / "imagesTr"
    spleen_lbl_dir = spleen_dir / "labelsTr"
    if not any(spleen_img_dir.glob("*.nii.gz")):
        print("Generating dummy MSD Spleen dataset...")
        for i in range(40):
            img_data = np.random.rand(16, 16, 16) * 100 - 50  # CT values
            mask_data = np.random.randint(0, 2, size=(16, 16, 16))  # Binary: 0, 1
            subject_name = f"spleen_{i:03d}.nii.gz"
            _write_nifti(spleen_img_dir / subject_name, img_data)
            _write_nifti(spleen_lbl_dir / subject_name, mask_data)
        print(f"Generated 40 dummy spleen records.")
    else:
        print("MSD Spleen dataset already has data.")

if __name__ == "__main__":
    generate_dummy_data()

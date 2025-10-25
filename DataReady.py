
"""
Use this code to get your BRATS 2019 dataset ready for semantic segmentation. 
Code can be divided into a few parts....

#Combine 
#Changing mask pixel values (labels) from 4 to 3 (as the original labels are 0, 1, 2, 4)
#Visualize


https://pypi.org/project/nibabel/

All BraTS multimodal scans are available as NIfTI files (.nii.gz) -> commonly used medical imaging format to store brain imagin data obtained using MRI and describe different MRI settings

T1: T1-weighted, native image, sagittal or axial 2D acquisitions, with 1–6 mm slice thickness.
T1c: T1-weighted, contrast-enhanced (Gadolinium) image, with 3D acquisition and 1 mm isotropic voxel size for most patients.
T2: T2-weighted image, axial 2D acquisition, with 2–6 mm slice thickness.
FLAIR: T2-weighted FLAIR image, axial, coronal, or sagittal 2D acquisitions, 2–6 mm slice thickness.

#Note: Segmented file name in Folder 355 has a weird name. Rename it to match others.

Prepare BraTS 2019 dataset for 3D U-Net training.

This script:
1. Loads NIfTI images (FLAIR, T1ce, T2) and masks.
2. Normalizes images to [0, 1].
3. Re-encodes masks from {0,1,2,4} to {0,1,2,3}.
4. Crops to 128x128x128 and stacks modalities into multi-channel arrays.
5. Converts masks to one-hot encoding.
6. Saves prepared numpy arrays for training.
7. Optionally splits dataset into train/val folders.
"""

import os
import glob
import random
import numpy as np
import nibabel as nib
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
from tifffile import imsave
import splitfolders

scaler = MinMaxScaler()

##########################
# Paths
TRAIN_DATASET_PATH = 'BraTS2019_TrainingData/MICCAI_BraTS2019_TrainingData/'
OUTPUT_DIR = 'BraTS2019_TrainingData/input_data_3channels/'
os.makedirs(os.path.join(OUTPUT_DIR, 'images'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'masks'), exist_ok=True)

##########################
# Get sorted file lists
flair_list = sorted(glob.glob(os.path.join(TRAIN_DATASET_PATH, '*/*flair.nii')))
t1ce_list = sorted(glob.glob(os.path.join(TRAIN_DATASET_PATH, '*/*t1ce.nii')))
t2_list   = sorted(glob.glob(os.path.join(TRAIN_DATASET_PATH, '*/*t2.nii')))
mask_list = sorted(glob.glob(os.path.join(TRAIN_DATASET_PATH, '*/*seg.nii')))

##########################
# Process each volume
for idx in range(len(flair_list)):
    print(f"Processing volume {idx+1}/{len(flair_list)}")

    # Load and normalize images
    flair = nib.load(flair_list[idx]).get_fdata()
    flair = scaler.fit_transform(flair.reshape(-1, flair.shape[-1])).reshape(flair.shape)

    t1ce = nib.load(t1ce_list[idx]).get_fdata()
    t1ce = scaler.fit_transform(t1ce.reshape(-1, t1ce.shape[-1])).reshape(t1ce.shape)

    t2 = nib.load(t2_list[idx]).get_fdata()
    t2 = scaler.fit_transform(t2.reshape(-1, t2.shape[-1])).reshape(t2.shape)

    # Load and process mask
    mask = nib.load(mask_list[idx]).get_fdata().astype(np.uint8)
    mask[mask == 4] = 3

    # Stack channels
    combined_img = np.stack([flair, t1ce, t2], axis=3)

    # Crop to 128x128x128
    combined_img = combined_img[56:184, 56:184, 13:141]
    mask = mask[56:184, 56:184, 13:141]

    # Only save volumes with non-zero voxels
    val, counts = np.unique(mask, return_counts=True)
    if (1 - (counts[0]/counts.sum())) > 0.01:
        mask = to_categorical(mask, num_classes=4)
        np.save(os.path.join(OUTPUT_DIR, 'images', f'image_{idx}.npy'), combined_img)
        np.save(os.path.join(OUTPUT_DIR, 'masks', f'mask_{idx}.npy'), mask)
        print("Saved!")
    else:
        print("Skipped (mostly background)")

##########################
# Optional: split into train and val
OUTPUT_SPLIT_DIR = 'BraTS2019_TrainingData/input_data_128/'
splitfolders.ratio(
    OUTPUT_DIR,
    output=OUTPUT_SPLIT_DIR,
    seed=42,
    ratio=(0.75, 0.25),
    group_prefix=None
)
print("Dataset split into train/val completed.")

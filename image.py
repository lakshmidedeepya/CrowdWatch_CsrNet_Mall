import random
import os
from PIL import Image
import numpy as np
import h5py
import cv2

def load_data(img_path, train=True):
    """
    Loads an image and its corresponding density map (.h5) for the Mall dataset.
    Applies optional random cropping and flipping if in training mode.

    Args:
        img_path (str): Path to image (.jpg)
        train (bool): Whether to apply data augmentation

    Returns:
        img (PIL.Image.Image): Loaded RGB image
        target (np.ndarray): Corresponding density map (downsampled by 8x)
    """

    #  1. Construct correct ground truth path
    # Replace 'frames' → 'ground_truth_density', '.jpg' → '.h5'
    gt_path = img_path.replace('frames', 'ground_truth_density').replace('.jpg', '.h5')
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"❌ Ground truth file not found:\n{gt_path}\n(from image {img_path})")

    #  2. Load image and density map
    img = Image.open(img_path).convert('RGB')
    with h5py.File(gt_path, 'r') as gt_file:
        target = np.asarray(gt_file['density'])

    #  3. (Optional) Data augmentation — only if train=True
    if train:
        crop_w, crop_h = img.size[0] // 2, img.size[1] // 2  # half-size crop
        dx = int(random.uniform(0, img.size[0] - crop_w))
        dy = int(random.uniform(0, img.size[1] - crop_h))

        img = img.crop((dx, dy, dx + crop_w, dy + crop_h))
        target = target[dy:dy + crop_h, dx:dx + crop_w]

        # Random horizontal flip (20% probability)
        if random.random() > 0.8:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            target = np.fliplr(target)

    #  4. Resize density map by 1/8 (CSRNet downsampling)
    target_h, target_w = target.shape
    target = cv2.resize(
        target,
        (target_w // 8, target_h // 8),
        interpolation=cv2.INTER_CUBIC
    ) * 64  # compensate for area scaling

    return img, target

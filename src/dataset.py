import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from .utils import make_roi_mask

class OCTDataset(Dataset):
    def __init__(self, folder, transform=None, roi_cfg=None):
        self.samples = []
        self.classes = sorted([d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.roi_cfg = roi_cfg or {'enabled': False}

        for cls in self.classes:
            path = os.path.join(folder, cls)
            for f in os.listdir(path):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append((os.path.join(path, f), self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if self.roi_cfg.get('enabled', False):
            mask = make_roi_mask(
                img.astype('float32') / 255.0,
                k=self.roi_cfg.get('k', 40),
                n_segments=self.roi_cfg.get('n_segments', 200),
                weights=self.roi_cfg.get('weights', (1.0, 1.0, 1.0)),
                atten=self.roi_cfg.get('atten', 0.15)
            )
            img = (img.astype('float32') / 255.0) * mask[..., None]
            img = (np.clip(img * 255.0, 0, 255)).astype('uint8')

        if self.transform:
            img = self.transform(img)
            
        return img, label

import numpy as np
import cv2
from skimage.segmentation import slic
from skimage.color import rgb2gray

def compute_entropy(vals):
    """Entropy on intensity values in [0..255]"""
    if len(vals) == 0:
        return 0.0
    hist, _ = np.histogram(vals, bins=256, range=(0,255), density=True)
    hist = hist + 1e-12
    return -float(np.sum(hist * np.log(hist)))

def compute_contrast(vals):
    if len(vals) == 0:
        return 0.0
    return float(np.std(vals))

def compute_saliency_map(img_gray):
    # fallback: blur diff
    blur = cv2.GaussianBlur(img_gray, (9,9), 0)
    sal_map = cv2.absdiff(img_gray, blur)
    sal_map = (sal_map - sal_map.min()) / (sal_map.max() - sal_map.min() + 1e-12)
    return sal_map

def fuse_segment_scores(entropy_n, contrast_n, saliency_n, weights=(1.0,1.0,1.0)):
    w1, w2, w3 = weights
    fused = w1*entropy_n + w2*contrast_n + w3*saliency_n
    if fused.max() - fused.min() < 1e-12:
        return fused
    return (fused - fused.min()) / (fused.max() - fused.min() + 1e-12)

def make_roi_mask(img_rgb_float, k=40, n_segments=200, weights=(1.0,1.0,1.0), atten=0.15):
    img_uint8 = (np.clip(img_rgb_float, 0, 1) * 255).astype('uint8')
    segments = slic(img_uint8, n_segments=n_segments, compactness=10, start_label=0)
    
    gray = rgb2gray(img_rgb_float) if img_rgb_float.shape[2] == 3 else img_rgb_float[...,0]
    gray_u8 = (np.clip(gray, 0, 1) * 255).astype('uint8')
    sal_map = compute_saliency_map(gray_u8)

    n_segs = int(segments.max()) + 1
    entropy_scores = np.zeros(n_segs, dtype=float)
    contrast_scores = np.zeros(n_segs, dtype=float)
    saliency_scores = np.zeros(n_segs, dtype=float)

    for sid in range(n_segs):
        mask = (segments == sid)
        if mask.sum() == 0:
            continue
        vals = gray_u8[mask]
        entropy_scores[sid] = compute_entropy(vals)
        contrast_scores[sid] = compute_contrast(vals)
        saliency_scores[sid] = float(np.mean(sal_map[mask]))

    def norm(x):
        if x.max() - x.min() < 1e-12:
            return np.zeros_like(x)
        return (x - x.min()) / (x.max() - x.min() + 1e-12)

    e_n = norm(entropy_scores)
    c_n = norm(contrast_scores)
    s_n = norm(saliency_scores)

    fused = fuse_segment_scores(e_n, c_n, s_n, weights)
    k = max(1, min(k, fused.shape[0]))
    top_ids = np.argsort(fused)[-k:]
    
    mask = np.ones(gray.shape, dtype=float) * float(atten)
    for sid in top_ids:
        mask[segments == sid] = 1.0
        
    return mask.astype('float32')

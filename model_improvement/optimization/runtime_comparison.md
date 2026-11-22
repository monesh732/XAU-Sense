# XGBoost Runtime Comparison — CPU vs GPU

**GPU:** NVIDIA Quadro T2000, 4 GB VRAM (CUDA available: True)
**Data:** ~1,200 training samples (fold 0 train+val), ~200 test samples

## CPU Runtime
- Training: 0.9389 s
- Prediction (mean): 4.62 ms ± 0.61 ms

## GPU Runtime (CUDA)
- Training: 0.8589 s
- Prediction (mean): 9.03 ms ± 9.54 ms

## Comparison
- Training time ratio (GPU/CPU): 0.91x
- Prediction time ratio (GPU/CPU): 1.95x
- **GPU is faster for training** on this dataset size
- **CPU is faster for prediction**

## Recommendation
- Use CPU for XGBoost (GPU overhead not justified on ~2,000 observations)
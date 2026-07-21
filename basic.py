import torch
import numpy as np

# ── 1. Tensors vs NumPy arrays ──────────────────────────────────────────────
# A PyTorch tensor is almost identical to a NumPy array
# The key difference: tensors can track gradients (for backprop)

np_array = np.array([[1, 2], [3, 4]], dtype=np.float32)
tensor = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)

print("Numpy :", np_array)
print("Tensor", tensor)

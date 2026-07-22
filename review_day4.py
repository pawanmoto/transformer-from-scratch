import numpy as np
import torch

# ── Exercise 1: Broadcasting ─────────────────────────────────────────────────
# Create a (4, 3) matrix of ones
# Add a different value to each ROW using a column vector
# Add a different value to each COLUMN using a row vector
# Print the shape of each result

X = np.ones((4, 3))

row_vals = np.array([10, 20, 30, 40]).reshape(4, 1)  # (4, 1) column vector
col_vals = np.array([1, 2, 3])  # (3,) row vector

print("Row broadcast:\n", X + row_vals)  # each row gets a different offset
print("Col broadcast:\n", X + col_vals)  # each col gets a different offset

# ── Exercise 2: axis operations ──────────────────────────────────────────────
# Create a (3, 4) matrix of random integers between 1 and 10
M = np.random.randint(1, 11, size=(3, 4))
print("\nMatrix:\n", M)
print("Column means (axis=0):", M.mean(axis=0))  # shape (4,)
print("Row means   (axis=1):", M.mean(axis=1))  # shape (3,)

# Mean-center the entire matrix (subtract each column's mean from that column)
M_centered = M - M.mean(axis=0)
print("\nColumn means after centering:", M_centered.mean(axis=0).round(10))

# ── Exercise 3: reshape chains ───────────────────────────────────────────────
# Start with a 1D array of 24 elements
# Reshape it to (4, 6), then to (2, 3, 4), then flatten back to 1D
# Print the shape at each step

a = np.arange(24)
b = a.reshape(4, 6)
c = b.reshape(2, 3, 4)
d = c.reshape(-1)

print("\nShapes:", a.shape, b.shape, c.shape, d.shape)


# ── Exercise 4: Autograd ─────────────────────────────────────────────────────
# Compute the gradient of z = 3x² + 2y with respect to x and y
# at x=2, y=5

x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(5.0, requires_grad=True)

z = 3 * x**2 + 2 * y

z.backward()

# dz/dx = 6x = 6*2 = 12
# dz/dy = 2
print("dz/dx:", x.grad)  # tensor(12.)
print("dz/dy:", y.grad)  # tensor(2.)

# ── Exercise 5: Tensor → NumPy → Tensor ─────────────────────────────────────
import numpy as np

original = np.linspace(0, 1, 6).reshape(2, 3)
t = torch.from_numpy(original)
back = t.numpy()

print("\nOriginal NumPy:\n", original)
print("As tensor:\n", t)
print("Back to NumPy:\n", back)
print("Same object?", np.shares_memory(original, back))  # True — no copy made

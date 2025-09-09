import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color

# Load grayscale image
image = io.imread(r"C:\Users\miaro\Desktop\Lab\Dataset\Dog\98.jpg")  # Use raw string for Windows paths
gray = color.rgb2gray(image)

h, w = gray.shape

# SVD decomposition
ATA=np.dot(gray.T, gray)
eigvals, eigenvectors=np.linalg.eigh(ATA)
idx=np.argsort(eigvals)[::-1]
eigvals=eigvals[idx]
V=eigenvectors[:,idx]

# Singular values
S = np.sqrt(np.maximum(eigvals, 0))

# Compute U using U = A V Σ^(-1)
U = np.dot(gray, V) / S

# Replace any NaNs from division by zero (if singular value is 0)
U = np.nan_to_num(U)

k = 20
S_k = np.diag(S[:k])
U_k = U[:, :k]
V_k = V[:, :k]

# Reconstruct compressed image
compressed_image = np.dot(U_k, np.dot(S_k, V_k.T))

# Memory sizes in MB
original_size_mb = gray.size * gray.itemsize / (1024 * 1024)
compressed_size_mb = (U_k.size + S_k.size + V_k.size) * gray.itemsize / (1024*1024)

print(f"Original image size: {original_size_mb:.2f} MB")
print(f"Compressed image size (SVD storage with k={k}): {compressed_size_mb:.2f} MB")


# Display original and compressed images
plt.figure(figsize=(12,6))

plt.subplot(1,2,1)
plt.title(f"Original\n{original_size_mb:.2f} MB")
plt.imshow(gray, cmap='gray')
plt.axis('off')

plt.subplot(1,2,2)
plt.title(f"Compressed (k={k})\n{compressed_size_mb:.2f} MB")
plt.imshow(compressed_image, cmap='gray')
plt.axis('off')

plt.show()

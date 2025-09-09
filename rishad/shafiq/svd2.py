import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# get the image
def getImgMat():
    img_path = 'sample.png'
    img = Image.open(img_path).convert('L')
    return np.array(img,dtype="float")


# Calculate the mean and subtract the items from matrix

img_matrix = getImgMat()
mean = np.mean(img_matrix)
standardized_mat = img_matrix - mean

print("Printing the mean value",mean)

# Compute the covariance matrix

# Step 1:  Find the total features sample
n_samples = standardized_mat.shape[0]

# Step 2:  Find covariance by (A^T @ A)/n_samples
cov_mat = (standardized_mat.T @ standardized_mat) / n_samples

print("Printing covariance matrix",cov_mat)

# Step 3: Find the eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eigh(cov_mat)

print("Printing eigenvalues, and eigenvectors",eigenvalues, eigenvectors)

sorted_eigen_val = np.argsort(eigenvalues)[::-1]
sorted_eigen_vec = eigenvectors[:,sorted_eigen_val]

k = 20

# Keep only the top sorted K components
top_k_eigen_vec = sorted_eigen_vec[:,:k]

# New basis

new_basis = top_k_eigen_vec.T @ standardized_mat

# Reconstruct the iamage

compressed_img = top_k_eigen_vec @ new_basis
compressed_img += mean


# Show the images side by side

ig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(img_matrix, cmap='gray')
axes[0].set_title("Original Image")
axes[0].axis('off')

axes[1].imshow(compressed_img, cmap='gray')
axes[1].set_title(f"Reconstructed Image (k={k})")
axes[1].axis('off')

plt.show()

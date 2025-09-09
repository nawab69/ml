import cv2
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

img_size = (64, 64)
k=20
# --- Load dataset ---
def load_images_from_folder(folder_path):
    images = []
    labels = []
    for label in os.listdir(folder_path):
        label_path = os.path.join(folder_path, label)
        if not os.path.isdir(label_path):
            continue
        for filename in os.listdir(label_path):
            img_path = os.path.join(label_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, img_size)
                images.append(img.flatten())  # Flatten image
                labels.append(label)  # keep string for now
    return np.array(images), np.array(labels)

dataset_folder = r"C:\Users\miaro\Desktop\Lab\Dataset"  # contains "cat" and "dog"
X, y = load_images_from_folder(dataset_folder)

# Encode string labels into numeric
le = LabelEncoder()
y = le.fit_transform(y)  
class_names = le.classes_   # ['cat', 'dog']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train SVM
# --- Feature extraction using top singular values ---
def top_singular_values(img, k=k):
    A = img.reshape(img_size)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return S[:k]

# --- Nearest neighbor classifier based on SVD ---
def nearest_classification(test_features, train_features, train_labels):
    preds = []
    for tf in test_features:
        dists = np.linalg.norm(train_features - tf, axis=1)
        preds.append(train_labels[np.argmin(dists)])
    return np.array(preds)

X_train_svd = np.array([top_singular_values(x, k) for x in X_train])
X_test_svd  = np.array([top_singular_values(x, k) for x in X_test])
# Predictions
y_pred = nearest_classification(X_test_svd, X_train_svd, y_train)

# print("Accuracy:", accuracy_score(y_test, y_pred))

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=class_names))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("svm_confusion_matrix.pdf", dpi=300, bbox_inches='tight')
plt.show()


# --- Plot test images with predicted vs actual labels ---
n_images = len(X_test)

plt.figure(figsize=(12, 12))
for i in range(min(25, n_images)):  # show at most 25 images
    plt.subplot(5, 5, i+1)
    plt.imshow(X_test[i].reshape(img_size), cmap="gray")
    pred_label = class_names[y_pred[i]]
    true_label = class_names[y_test[i]]
    color = "green" if pred_label == true_label else "red"
    plt.title(f"P:{pred_label}\nT:{true_label}", color=color, fontsize=9)
    plt.axis("off")

plt.tight_layout()
plt.show()

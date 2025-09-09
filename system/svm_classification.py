from ast import Load
import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


dog_folder = "Dataset/Dog"
cat_folder = "Dataset/Cat"

img_size = (128, 128)

def load_images_from_folder(folder, label):
    data = []
    labels = []
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        
        if img is not None:
            img = cv2.resize(img, img_size)
            data.append(img.flatten())
            labels.append(label)
    return data, labels

#load images
dog_data, dog_labels = load_images_from_folder(dog_folder, 1)
cat_data, cat_labels = load_images_from_folder(cat_folder, 0)

# Combine data and labels
X = np.array(dog_data + cat_data)
y = np.array(dog_labels + cat_labels)

print(f"Total samples: {len(y)}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

svm = SVC(kernel='linear', C=1.0, random_state=42)
svm.fit(X_train, y_train)

y_pred = svm.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")


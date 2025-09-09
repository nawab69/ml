import torch
import matplotlib.pyplot as plt
from sklearn import datasets

class LDA:
    def __init__(self, n_components):
        self.n_components=n_components
        self.components=None
        self.mean=None
        pass

    def fit(self, X, y):
        if not isinstance(X, torch.Tensor): X=torch.tensor(X, dtype=torch.float32)
        if not isinstance(y, torch.Tensor): y=torch.tensor(y, dtype=torch.float32)
        category=torch.unique(y)
        n_samples, n_features=X.shape
        sw=torch.zeros((n_features, n_features), dtype=torch.float32)
        sb=torch.zeros((n_features, n_features),dtype=torch.float32)
        X_mean=torch.mean(X, dim=0)
        for c in category:
            X_c=X[y==c]
            n_c=X_c.shape[0]

            mean_c=torch.mean(X_c, dim=0)
            Xc_centered=X_c-mean_c
            sw+=Xc_centered.T@Xc_centered

            global_diff=(mean_c-X_mean)
            cov=global_diff.T@global_diff
            sb+=n_c*cov
        
        s= torch.inverse(sw)@sb
        eigenvalues, eigenvectors=torch.linalg.eigh(s)
        sorted_idx=torch.argsort(eigenvalues, descending=True)
        eigenvalues=eigenvalues[sorted_idx]

        self.components=eigenvectors[:, sorted_idx[:self.n_components]]
        self.mean=X_mean
    
    def transform(self,X):
        if not isinstance(X, torch.Tensor): X=torch.tensor(X, dtype=torch.float32)
        X_centered = X - self.mean
        return X_centered@self.components
    

if __name__=="__main__":
    data=datasets.load_iris()
    X=data.data
    y=data.target

    lda=LDA(n_components=2)
    lda.fit(X,y)
    X_projected=lda.transform(X)

    print("Shape of X:", X.shape)
    print("Shape of X_projected:", X_projected.shape)

    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.scatter(X[:,0], X[:,1], c=y, edgecolors="None",alpha=0.8,cmap=plt.cm.get_cmap("viridis",3))
    plt.xlabel("Sepal length")
    plt.ylabel("Sepal width")
    plt.title("Original Data (First 2 Features)")
    plt.colorbar()

    plt.subplot(1,2,2)
    plt.scatter(X_projected[:,0], X_projected[:,1], c=y, edgecolors="None",alpha=0.8,cmap=plt.cm.get_cmap("viridis",3))
    plt.xlabel("Sepal length")
    plt.ylabel("Sepal width")
    plt.title("Projected Data (First 2 Features)")
    plt.colorbar()

    plt.show()
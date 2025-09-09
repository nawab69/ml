import numpy as np


class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr=learning_rate
        self.lambda_param=lambda_param
        self.n_iters=n_iters
        self.w=None
        self.b=None
        pass
    
    def fit(self, X,y):
        # Convert labels form {0,1} to {-1,1}
        y_=np.where(y<=0,-1,1)
        n_samples,n_features=X.shape

        #Initialize weights
        self.w=np.zeros(n_features)
        self.b=0

        #Gradient Descent
        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx]*(np.dot(x_i, self.w)+self.b)>=1
                if condition:
                    dw=2*self.lambda_param*self.w
                    db=0
                else:
                    dw=2*self.lambda_param*self.w-np.dot(x_i, y_[idx])
                    db=-y_[idx]

                # Update weights
                self.w-=self.lr*dw
                self.b-=self.lr*db
    
    def predict(self,X):
        approx=np.dot(X, self.w)+self.b
        return np.sign(approx)

if __name__=="__main__":
    from sklearn.datasets import make_blobs
    import matplotlib.pyplot as plt

    # Genrate toy dataset
    X,y=make_blobs(n_samples=50, n_features=2, centers=2, cluster_std=1.05, random_state=40)
    y=np.where(y==0,-1,1)

    # Train custom SVM
    clf=SVM(n_iters=2000)
    clf.fit(X,y)
    predictions=clf.predict(X)

    # Accuracy
    acc=np.mean(predictions==y)
    print("Accuracy:", acc)

    # Plot decision boundary
    def plot_svm(clf, X, y):
        def get_hyperplane_value(x, w, b, offset):
            return (-w[0] * x + b + offset) / w[1]
        fig =plt.figure()
        ax=fig.add_subplot(1,1,1)
        plt.scatter(X[:,0], X[:,1], c=y)

        x0_1 = np.amin(X[:,0])
        x0_2 = np.amax(X[:,0])

        x1_1=get_hyperplane_value(x0_1, clf.w, clf.b,0)
        x1_2=get_hyperplane_value(x0_2, clf.w, clf.b,0)

        x1_1_m=get_hyperplane_value(x0_1, clf.w, clf.b,-1)
        x1_2_m=get_hyperplane_value(x0_2, clf.w, clf.b,-1)

        x1_1_p=get_hyperplane_value(x0_1, clf.w, clf.b,1)
        x1_2_p=get_hyperplane_value(x0_2, clf.w, clf.b,1)

        ax.plot([x0_1, x0_2], [x1_1, x1_2], "y--")
        ax.plot([x0_1, x0_2], [x1_1_m, x1_2_m], "k")
        ax.plot([x0_1, x0_2], [x1_1_p, x1_2_p], "k")

        plt.show()
    
    plot_svm(clf, X,y)

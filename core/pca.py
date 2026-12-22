import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def functional_pca(F, n_components=None):
    F = np.asarray(F)

    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(F)

    mean_function = pca.mean_
    components = pca.components_
    eigenvalues = pca.explained_variance_
    explained_variance_ratio = pca.explained_variance_ratio_

    return scores, pca


def main():
    x_points = np.linspace(0, 1, 100)

    f1 = np.sin(np.pi*x_points)
    f2 = np.cos(np.pi*x_points)
    f3 = f1 + 0.01*x_points
    f4 = -np.sin(np.pi*x_points)
    # plt.plot(x_points, f4)
    # plt.plot(x_points, f1)
    # plt.grid()
    # plt.show()

    scores, pca = functional_pca(np.vstack((f1, f2, f3, f4)))

    plt.scatter(scores[:, 0], scores[:, 1], label='Critical Point')

    for i, label in enumerate(["f1=sin", "f2=cos", "f3=sin+trend", "f4=-sin"]):
        plt.text(scores[i, 0], scores[i, 1], label)

    # Assuming 'pca' was fitted on f1-f4
    f5 = np.cos(np.pi * x_points)  # New function
    f5_reshaped = f5.reshape(1, -1)     # Sklearn expects (n_samples, n_features)
    print(f5_reshaped)
    # Project f5 into the same PC1/PC2 space
    score_f5 = pca.transform(f5_reshaped)

    # Plot f5 alongside the original scores
    # plt.scatter(score_f5[0, 0], score_f5[0, 1], color='red', label='f5 (New)')

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Functions in PCA Space")
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == '__main__':
    main()
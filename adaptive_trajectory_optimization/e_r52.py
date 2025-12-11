from grid_env_ideal_obs_repeat_task import *
from grid_agent import *
from checkpoint_utils import *
from maze_factory import *
from replay_config import *
import argparse
import json
import sys
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
import random
from sklearn.decomposition import PCA
from matplotlib.animation import FuncAnimation
from sklearn.cluster import KMeans
import threading
import mplcursors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
from matplotlib.widgets import Button
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from scipy.optimize import curve_fit
from scipy.fft import fft2,ifft2
from scipy.fft import fftn, ifftn
from scipy.interpolate import Rbf
import scipy.signal
from scipy.ndimage import gaussian_filter
from ripser import ripser
from persim import plot_diagrams
from scipy.spatial.distance import pdist, squareform

# Parameters
image_size = 500
num_nodes = 38
sigma = 1
peak_value = 10
sample_start_x, sample_start_y = 65, 48
sample_size = 41
step = 2
sample_range = 100

# Derived parameters
dx = image_size / (num_nodes - 1)
dy = dx * np.sqrt(3) / 2

X = []
Y = []

# Draw the nodes of the hexagonal grid
for i in range(num_nodes):
    for j in range(num_nodes):
        if i % 2 == 0:
            x = j * dx
        else:
            x = j * dx + dx / 2
        y = i * dy
        
        X.append(x)
        Y.append(y)
X = np.array(X)
Y = np.array(Y)

print(X.shape)
print(Y.shape)

# draw X/Y on an image
img = np.zeros((image_size, image_size))
for i in range(X.shape[0]):
    x = int(X[i])
    y = int(Y[i])

    if x < image_size and y < image_size:
        img[x, y] = peak_value

# apply gaussian blur on img use a 5x5 kernel
img = gaussian_filter(img, sigma=sigma)

# 从(65,48)开始，取一个大小为(21,21)的区域，滑动这个窗口，每次拷贝一个局部图像出来
# 滑动方式是，以3为步长，从左到右15次，从上到下15次

imgs = []

for i in range(sample_range):
    for j in range(sample_range):
        x = sample_start_x + i * step
        y = sample_start_y + j * step
        img_sample = img[x:x+sample_size, y:y+sample_size]
        imgs.append(img_sample)
imgs = np.array(imgs)
print("imgs.shape: ", imgs.shape)

# plt.imshow(img, cmap='viridis', interpolation='nearest')
# plt.show()

# for i in range(sample_range):
#     for j in range(sample_range):
#         plt.imshow(imgs[i*15+j], cmap='viridis', interpolation='nearest')
#         plt.show()

# 重组 neural population
imgs_reshaped = imgs.reshape((imgs.shape[0], imgs.shape[1]*imgs.shape[2]))
print("imgs_reshaped.shape: ", imgs_reshaped.shape)

# 将 imgs_reshaped 的两个维度交换，变成 neural_population
neural_population = imgs_reshaped.T
print("neural_population.shape: ", neural_population.shape)

# 对 neural_population 进行 PCA
pca = PCA()
pca.fit(neural_population)
neural_population_pca = pca.transform(neural_population)
print("shape of neural_population_pca: ", neural_population_pca.shape)

neuron_idx = 500
# 筛选出neural_population第二维是neuron_idx的，大于1的数据
neural_population_pca_filtered = neural_population_pca[neural_population[:, neuron_idx] > 0.3]
print("shape of neural_population_pca_filtered: ", neural_population_pca_filtered.shape)

# 绘制 PCA 的前三维
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(neural_population_pca[:, 0], neural_population_pca[:, 1], neural_population_pca[:, 2])
ax.scatter(neural_population_pca_filtered[:, 0], neural_population_pca_filtered[:, 1], neural_population_pca_filtered[:, 2], c='r', s=100)
# # 绘制 neural_population_pca 的前三维散点图，并且按照点的序号，决定每个点的颜色
# ax.scatter(neural_population_pca[:, 0], neural_population_pca[:, 1], neural_population_pca[:, 2], c=range(neural_population_pca.shape[0]), cmap='viridis')
plt.show()


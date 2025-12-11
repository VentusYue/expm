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
from flax import linen as nn

from jax import tree_util

from cca_zoo.linear import CCA, rCCA
from cca_zoo.model_selection import GridSearchCV
# from cca_zoo.deep import (
#     DCCA,
#     DCCA_EY,
#     DCCA_NOI,
#     DCCA_SDL,
#     BarlowTwins,
#     VICReg,
#     architectures,
# )
# from cca_zoo.visualisation import (
#     ScoreScatterDisplay,
#     UMAPScoreDisplay,
#     TSNEScoreDisplay,
# )

import numpy as np
from scipy.linalg import qr, svd, inv
import logging
def canoncorr(X0: np.array, Y0: np.array, fullReturn: bool = False) -> np.array:
    """
    Canonical Correlation Analysis (CCA) with added diagnostics and preprocessing
    
    Parameters:
    X, Y: (samples/observations) x (features) matrix
    fullReturn: whether all outputs should be returned or just `r` be returned
    
    Returns: A, B, r, U, V (if fullReturn is True) or just r (if fullReturn is False)
    A, B: Canonical coefficients for X and Y
    U, V: Canonical scores for the variables X and Y
    r: Canonical correlations
    """
    n, p1 = X0.shape
    p2 = Y0.shape[1]
    
    # Data diagnostics
    print(f"X shape: {X0.shape}, Y shape: {Y0.shape}")
    print(f"X condition number: {np.linalg.cond(X0)}")
    print(f"Y condition number: {np.linalg.cond(Y0)}")
    
    if p1 >= n or p2 >= n:
        logging.warning('Not enough samples, might cause problems')

    # Preprocessing: Standardize the variables
    X = (X0 - np.mean(X0, 0)) / np.std(X0, 0)
    Y = (Y0 - np.mean(Y0, 0)) / np.std(Y0, 0)
        
    # X = (X0 - np.mean(X0, 0))
    # Y = (Y0 - np.mean(Y0, 0))

    # Factor the inputs, and find a full rank set of columns if necessary
    Q1, T11, perm1 = qr(X, mode='economic', pivoting=True)
    Q2, T22, perm2 = qr(Y, mode='economic', pivoting=True)

    # Determine ranks with a more stringent threshold
    tol = np.finfo(float).eps * 100  # Increased tolerance
    rankX = np.sum(np.abs(np.diagonal(T11)) > tol * np.abs(T11[0, 0]))
    rankY = np.sum(np.abs(np.diagonal(T22)) > tol * np.abs(T22[0, 0]))

    print(f"Rank of X: {rankX}, Rank of Y: {rankY}")

    if rankX == 0:
        raise ValueError('X has zero rank')
    elif rankX < p1:
        logging.warning('X is not full rank')
        Q1 = Q1[:, :rankX]
        T11 = T11[:rankX, :rankX]

    if rankY == 0:
        raise ValueError('Y has zero rank')
    elif rankY < p2:
        logging.warning('Y is not full rank')
        Q2 = Q2[:, :rankY]
        T22 = T22[:rankY, :rankY]

    # Compute canonical coefficients and canonical correlations
    d = min(rankX, rankY)
    # L, D, M = svd(Q1.T @ Q2, full_matrices=False)
    L,D,M = svd(Q1.T @ Q2, full_matrices=True, check_finite=True, lapack_driver='gesdd')
    M = M.T

    A = inv(T11) @ L[:, :d] * np.sqrt(n - 1)
    B = inv(T22) @ M[:, :d] * np.sqrt(n - 1)
    r = D[:d]
    
    # Remove roundoff errors
    r = np.clip(r, 0, 1)

    if not fullReturn:
        return r

    # Put coefficients back to their full size and correct order
    A_full = np.zeros((p1, d))
    A_full[perm1, :] = np.vstack((A, np.zeros((p1 - rankX, d))))
    
    B_full = np.zeros((p2, d))
    B_full[perm2, :] = np.vstack((B, np.zeros((p2 - rankY, d))))

    # Compute the canonical variates
    U = X @ A_full
    V = Y @ B_full

    return A_full, B_full, r, U, V

def plot_lollipop(scores, title="Lollipop Plot of Scores", xlabel="Index", ylabel="Score", figsize=(12, 6)):
    """
    绘制带连线和数值标注的棒棒糖图，数值保留两位小数，x轴标签从1开始
    
    参数:
    scores : list 或 numpy array
        要绘制的数据
    title : str, 可选
        图表标题
    xlabel : str, 可选
        x轴标签
    ylabel : str, 可选
        y轴标签
    figsize : tuple, 可选
        图表大小
    """
    
    # 创建对应的 x 值
    x = np.arange(len(scores))

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 绘制垂直线
    ax.vlines(x, 0, scores, colors='gray', lw=1, alpha=0.5)

    # 绘制数据点并连线
    ax.plot(x, scores, color='black', marker='o', markersize=8, linestyle='-', linewidth=1)

    # 添加数值标注，保留两位小数
    for i, score in enumerate(scores):
        ax.annotate(f'{score:.2f}', (i, score), textcoords="offset points", 
                    xytext=(0,10), ha='center', va='bottom', fontsize=8)

    # 设置坐标轴范围
    ax.set_xlim(-0.5, len(scores) - 0.5)
    ax.set_ylim(0, max(scores) * 1.2)  # 增加上界以容纳标注

    # 设置标题和标签
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 移除网格线
    ax.grid(False)

    # 调整 x 轴刻度，标签从1开始
    ax.set_xticks(x)
    ax.set_xticklabels(range(1, len(scores) + 1))

    # 设置 y 范围 0-1
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    plt.show()



# 生成一个(4000,128)的随机矩阵，每个元素分布在[-1,1]之间
X = np.random.uniform(-1, 1, (4000, 128))
# 生成随机噪声
noise = np.random.uniform(0.5, 1, (4000, 128))

Y = X + noise

r = canoncorr(X, Y, fullReturn=False)

plot_lollipop(r, title="Canonical Correlation Coefficients", xlabel="Canonical Component", ylabel="Correlation Coefficient")

exit()

A = [
[1000, 1],
[2000, 2],
[3000, 3]
]
A = np.array(A)
# 对 A 进行QR分解
Q, R = qr(A, mode='economic')
print("Q:")
print(Q)
print("R:")
print(R)

A_std = (A - np.mean(A, axis=0)) / np.std(A, axis=0)
Q, R = qr(A_std, mode='economic')
print("Q:")
print(Q)
print("R:")
print(R)

exit()

sbp = [120, 109, 130, 121, 135, 140]
dbp = [76, 80, 82, 78, 85, 87]
height = [165, 180, 170, 185, 180, 187]
weight = [60, 80, 70, 85, 90, 87]

x1, x2, y1, y2 = np.array(sbp), np.array(dbp), np.array(height), np.array(weight)

# 计算 x1 和 x2 的 covariance matrix
cov_x1_x2 = np.cov(x1, x2, ddof=0)
print("Covariance matrix of x1 and x2:")
print(cov_x1_x2)

cov_y1_y2 = np.cov(y1, y2, ddof=0)
print("Covariance matrix of y1 and y2:")
print(cov_y1_y2)

cov_matrix = np.cov(np.array([x1, x2]), np.array([y1, y2]))[:2, 2:]
print("Covariance matrix:")
print(cov_matrix)

x1_centered, x2_centered = x1 - np.mean(x1), x2 - np.mean(x2)
y1_centered, y2_centered = y1 - np.mean(y1), y2 - np.mean(y2)
X = np.array([x1_centered, x2_centered]).T
Y = np.array([y1_centered, y2_centered]).T

# print(x1_centered)

cov_x_y = np.matmul(X.T, Y) / (len(x1) - 1)

print("Covariance of x and y:")
print(cov_x_y)
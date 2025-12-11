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

# from cca_zoo.linear import CCA, rCCA
# from cca_zoo.model_selection import GridSearchCV
# import seaborn as sns
import logging
import matplotlib.pyplot as plt
# import seaborn as sns
import pandas as pd

import numpy as np
from scipy.linalg import qr, svd, inv
import logging

from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr

from sklearn.neighbors import NearestNeighbors

from scipy.stats import qmc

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


def plot_lollipop(scores, title="Lollipop Plot of Scores", xlabel="Index", ylabel="Score", figsize=(12, 6), y_lim=(0, 1.1)):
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
    ax.set_ylim(y_lim)

    plt.tight_layout()
    plt.show()

def plot_double_lollipop(scores1, scores2, pearson_R, label1="Series 1", label2="Series 2", title="Double Lollipop Plot of Scores", xlabel="Index", ylabel="Score", figsize=(12, 6), y_lim=(0, 1.1)):
    """
    绘制两个带连线和数值标注的棒棒糖图，数值保留两位小数，x轴标签从1开始，并显示Pearson相关系数
    
    参数:
    scores1, scores2 : list 或 numpy array
        要绘制的两组数据
    pearson_R : float
        Pearson相关系数
    label1, label2 : str, 可选
        两条曲线的标签名称
    title : str, 可选
        图表标题
    xlabel : str, 可选
        x轴标签
    ylabel : str, 可选
        y轴标签
    figsize : tuple, 可选
        图表大小
    y_lim : tuple, 可选
        y轴范围
    """
    
    # 确保两组数据等长
    assert len(scores1) == len(scores2), "两组数据长度必须相等"
    
    # 创建对应的 x 值
    x = np.arange(len(scores1))

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 绘制第一组数据
    ax.vlines(x, 0, scores1, colors='blue', lw=1, alpha=0.5)
    ax.plot(x, scores1, color='blue', marker='o', markersize=8, linestyle='-', linewidth=1, label=label1)
    for i, score in enumerate(scores1):
        ax.annotate(f'{score:.2f}', (i, score), textcoords="offset points", 
                    xytext=(0,10), ha='center', va='bottom', fontsize=8, color='blue')

    # 绘制第二组数据
    ax.vlines(x, 0, scores2, colors='red', lw=1, alpha=0.5)
    ax.plot(x, scores2, color='red', marker='o', markersize=8, linestyle='-', linewidth=1, label=label2)
    for i, score in enumerate(scores2):
        ax.annotate(f'{score:.2f}', (i, score), textcoords="offset points", 
                    xytext=(0,-15), ha='center', va='top', fontsize=8, color='red')

    # 设置坐标轴范围
    ax.set_xlim(-0.5, len(scores1) - 0.5)
    ax.set_ylim(y_lim)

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
    ax.set_xticklabels(range(1, len(scores1) + 1))

    # 添加图例
    ax.legend()

    # 在画面显眼位置添加 Pearson 相关系数
    ax.text(0.95, 0.95, f'Pearson R = {pearson_R:.3f}', 
            horizontalalignment='right', verticalalignment='top', 
            transform=ax.transAxes, fontsize=14, fontweight='bold', 
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

    plt.tight_layout()
    plt.show()


def progress_bar(current, total, barLength = 100):
    percent = float(current) * 100 / total
    arrow = '-' * int(percent/100 * barLength - 1) + '>'
    spaces = ' ' * (barLength - len(arrow))

    print('Progress: [%s%s] %d %%' % (arrow, spaces, percent), end='\r')
    sys.stdout.flush()

@partial(jax.jit, static_argnums=(3,))
def model_forward(variables, state, x, model):
    """ forward pass of the model
    """
    return model.apply(variables, state, x)

@jit
def get_action(y):
    return jnp.argmax(y)
get_action_vmap = jax.vmap(get_action)

# load landscape and states from file
def load_task(pth = "./logs/task.json", display = True):
    # open json file
    with open(pth, "r") as f:
        data = json.load(f)
        landscape = data["data"]
        state = data["state"]
        goal = data["goal"]
        if display:
            print("state: ", state)
            print("goal: ", goal)
            print("landscape: ", landscape)
    return landscape, state, goal


def preprocess(trjs, max_length):
    processed_trjs = []
    for i in range(trjs.shape[0]):
        trj = trjs[i]
        if trj.shape[0] < max_length:
            last_element = trj[-1]
            processed_trj = np.concatenate([trj, np.repeat(last_element[np.newaxis,:], max_length - trj.shape[0], axis=0)], axis=0)
            processed_trjs.append(processed_trj)
        else:
            processed_trjs.append(trj)
    processed_trjs = np.array(processed_trjs)
    return processed_trjs
    
@jax.jit
def build_radiance_field(p):
    img = jnp.zeros((21, 21))
    top = 10
    bottom = 0
    effective_radius = 21*1.414
    px, py = p[0], p[1]

    x_coord_map = jnp.arange(img.shape[0])
    x_coord_map = jnp.repeat(x_coord_map[:, jnp.newaxis], img.shape[1], axis=1)

    y_coord_map = jnp.arange(img.shape[1])
    y_coord_map = jnp.repeat(y_coord_map[jnp.newaxis, :], img.shape[0], axis=0)
    
    dist = jnp.sqrt((x_coord_map - px)**2 + (y_coord_map - py)**2)
    img = jnp.where(dist < effective_radius,
                    (top - bottom) * (effective_radius - dist) / effective_radius + bottom,
                    img)
    return img

@jax.jit
def get_max_radiance_field(imgs):
    img = jnp.max(imgs, axis=0)
    return img

@jax.jit
def build_ridge(A):

    # 将 A 的第一个点对齐到 (10,10)
    A = A-A[0]+jnp.array([10,10])

    # 使用 jnp.map 来并行计算每个辐射场图像
    imgs = jax.vmap(build_radiance_field)(A)
    img = get_max_radiance_field(imgs)
    return img

build_ridge_vmap = jax.vmap(build_ridge)


def compute_trajectory_manifold():

    """ parse arguments
    """
    rpl_config = ReplayConfig()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_pth", type=str, default=rpl_config.model_pth)
    parser.add_argument("--map_size", type=int, default=rpl_config.map_size)
    parser.add_argument("--task_pth", type=str, default=rpl_config.task_pth)
    parser.add_argument("--log_pth", type=str, default=rpl_config.log_pth)
    parser.add_argument("--nn_size", type=int, default=rpl_config.nn_size)
    parser.add_argument("--nn_type", type=str, default=rpl_config.nn_type)
    parser.add_argument("--show_kf", type=str, default=rpl_config.show_kf)
    parser.add_argument("--visualization", type=str, default=rpl_config.visualization)
    parser.add_argument("--video_output", type=str, default=rpl_config.video_output)
    parser.add_argument("--life_duration", type=int, default=rpl_config.life_duration)

    args = parser.parse_args()

    rpl_config.model_pth = args.model_pth
    rpl_config.map_size = args.map_size
    rpl_config.task_pth = args.task_pth
    rpl_config.log_pth = args.log_pth
    rpl_config.nn_size = args.nn_size
    rpl_config.nn_type = args.nn_type
    rpl_config.show_kf = args.show_kf
    rpl_config.visualization = args.visualization
    rpl_config.video_output = args.video_output
    rpl_config.life_duration = args.life_duration

    nn_type = ''
    if rpl_config.nn_type == "vanilla":
        nn_type = "vanilla"
    elif rpl_config.nn_type == "gru":
        nn_type = "gru"

    def load_data_and_compute(nn_type, seq_len, redundancy, diverse_set_capacity):

        rnn_limit_rings_file_name = "./logs/rnn_limit_rings_of_best_estimation_" + nn_type + "_" + str(seq_len) + "_" + str(redundancy) + "_" + str(diverse_set_capacity) + ".npz"
        # 载入 npz 文件
        rnn_limit_rings_of_best_estimation_file = np.load(rnn_limit_rings_file_name)

        # 获取 npz 文件中的所有对象名称
        matrix_names = rnn_limit_rings_of_best_estimation_file.files

        rnn_limit_rings_of_best_estimation = []

        # 遍历对象名称，访问和操作每个矩阵对象
        for name in matrix_names:
            matrix = rnn_limit_rings_of_best_estimation_file[name]
            # 在这里进行对矩阵对象的操作
            # 例如，打印矩阵的形状
            # print(f"Matrix '{name}' shape: {matrix.shape}")
            rnn_limit_rings_of_best_estimation.append(matrix)

        # 求 rnn_limit_rings_of_best_estimation 的中心位置序列
        rnn_limit_rings_of_best_estimation_center = []
        for i in range(len(rnn_limit_rings_of_best_estimation)):
            # 判断 rnn_limit_rings_of_best_estimation[i] 是否为空
            if rnn_limit_rings_of_best_estimation[i].shape[0] == 0:
                # 加入一个 128 的 nan 向量
                rnn_limit_rings_of_best_estimation_center.append(np.full((128,), 0))
            else:
                rnn_limit_rings_of_best_estimation_center.append(np.mean(rnn_limit_rings_of_best_estimation[i], axis=(0,1)))

        rnn_limit_rings_of_best_estimation_center = np.array(rnn_limit_rings_of_best_estimation_center)
        print("rnn_limit_rings_of_best_estimation_center.shape: ", rnn_limit_rings_of_best_estimation_center.shape)

        file_name = "obs_data_" + nn_type + "_" + str(seq_len) + "_" + str(redundancy) + "_" + str(diverse_set_capacity) + ".npz"
        obs_file = np.load("./logs/" + file_name)
        diverse_set_trajectoies = obs_file["diverse_set_trajectoies"]
        print("diverse_set_trajectoies.shape: ", diverse_set_trajectoies.shape)

        return rnn_limit_rings_of_best_estimation_center, diverse_set_trajectoies
    
    configs = [

        # [nn_type, 6, 1, 100],
        # [nn_type, 7, 1, 100],
        # [nn_type, 8, 1, 100],
        # [nn_type, 9, 1, 100],
        # [nn_type, 10, 1, 100],
        # [nn_type, 11, 1, 100],
        # [nn_type, 12, 1, 100],
        # [nn_type, 13, 1, 100],
        # [nn_type, 14, 1, 100],
        # [nn_type, 15, 1, 100],

        [nn_type, 5, 1, 400],
        [nn_type, 6, 1, 400],
        [nn_type, 7, 1, 400],
        [nn_type, 8, 1, 400],
        [nn_type, 9, 1, 400],
        [nn_type, 10, 1, 400],
        [nn_type, 11, 1, 400],
        [nn_type, 12, 1, 400],
        [nn_type, 13, 1, 400],
        [nn_type, 14, 1, 400],
        
        ]

    diverse_set_trajectoies = []
    for i in range(len(configs)):
        _, dts = load_data_and_compute(configs[i][0], configs[i][1], configs[i][2], configs[i][3])
        diverse_set_trajectoies.append(dts)

    diverse_set_trajectoies_mat = []
    for i in range(len(diverse_set_trajectoies)):
        length_aligned_trj = preprocess(diverse_set_trajectoies[i], configs[-1][1])
        diverse_set_trajectoies_mat.append(length_aligned_trj)
        # print("diverse_set_trajectoies_mat[i].shape: ", diverse_set_trajectoies_mat[i].shape)
    diverse_set_trajectoies_mat = np.concatenate(diverse_set_trajectoies_mat, axis=0)
    print("diverse_set_trajectoies_mat.shape: ", diverse_set_trajectoies_mat.shape)

    diverse_set_trajectoies_mat_linear = diverse_set_trajectoies_mat.reshape(diverse_set_trajectoies_mat.shape[0], diverse_set_trajectoies_mat.shape[1]*diverse_set_trajectoies_mat.shape[2])
    print("diverse_set_trajectoies_mat_linear.shape: ", diverse_set_trajectoies_mat_linear.shape)


    """ version2: 对 ridge_images 进行 PCA
    """
    ridge_images = build_ridge_vmap(diverse_set_trajectoies_mat)
    print("RIs.shape: ", ridge_images.shape)
    # 将 RIs 从 (100, 21, 21) 转换成 (100, 441)
    ridge_images = ridge_images.reshape(ridge_images.shape[0], ridge_images.shape[1] * ridge_images.shape[2])
    print("RIs.shape: ", ridge_images.shape)

    # 对 ridge_images 进行 PCA
    pca = PCA()
    pca.fit(ridge_images)
    ridge_images_pca = pca.transform(ridge_images)

    ridge_images_pca_grouped = []
    for i in range(len(configs)):
        ridge_images_pca_grouped.append(ridge_images_pca[i*configs[i][3]:(i+1)*configs[i][3]])
        print("ridge_images_pca_grouped[i].shape: ", ridge_images_pca_grouped[i].shape)

    return copy.deepcopy(ridge_images_pca_grouped), copy.deepcopy(configs), copy.deepcopy(ridge_images)

def compute_policyring_manifold():

    """ parse arguments
    """
    rpl_config = ReplayConfig()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_pth", type=str, default=rpl_config.model_pth)
    parser.add_argument("--map_size", type=int, default=rpl_config.map_size)
    parser.add_argument("--task_pth", type=str, default=rpl_config.task_pth)
    parser.add_argument("--log_pth", type=str, default=rpl_config.log_pth)
    parser.add_argument("--nn_size", type=int, default=rpl_config.nn_size)
    parser.add_argument("--nn_type", type=str, default=rpl_config.nn_type)
    parser.add_argument("--show_kf", type=str, default=rpl_config.show_kf)
    parser.add_argument("--visualization", type=str, default=rpl_config.visualization)
    parser.add_argument("--video_output", type=str, default=rpl_config.video_output)
    parser.add_argument("--life_duration", type=int, default=rpl_config.life_duration)

    args = parser.parse_args()

    rpl_config.model_pth = args.model_pth
    rpl_config.map_size = args.map_size
    rpl_config.task_pth = args.task_pth
    rpl_config.log_pth = args.log_pth
    rpl_config.nn_size = args.nn_size
    rpl_config.nn_type = args.nn_type
    rpl_config.show_kf = args.show_kf
    rpl_config.visualization = args.visualization
    rpl_config.video_output = args.video_output
    rpl_config.life_duration = args.life_duration

    nn_type = ''
    if rpl_config.nn_type == "vanilla":
        nn_type = "vanilla"
    elif rpl_config.nn_type == "gru":
        nn_type = "gru"

    def load_data_and_compute(nn_type, seq_len, redundancy, diverse_set_capacity):

        rnn_limit_rings_file_name = "./logs/rnn_limit_rings_of_best_estimation_" + nn_type + "_" + str(seq_len) + "_" + str(redundancy) + "_" + str(diverse_set_capacity) + ".npz"
        # 载入 npz 文件
        rnn_limit_rings_of_best_estimation_file = np.load(rnn_limit_rings_file_name)

        # 获取 npz 文件中的所有对象名称
        matrix_names = rnn_limit_rings_of_best_estimation_file.files

        rnn_limit_rings_of_best_estimation = []

        # 遍历对象名称，访问和操作每个矩阵对象
        for name in matrix_names:
            matrix = rnn_limit_rings_of_best_estimation_file[name]
            # 在这里进行对矩阵对象的操作
            # 例如，打印矩阵的形状
            # print(f"Matrix '{name}' shape: {matrix.shape}")
            rnn_limit_rings_of_best_estimation.append(matrix)

        # 求 rnn_limit_rings_of_best_estimation 的中心位置序列
        rnn_limit_rings_of_best_estimation_center = []
        for i in range(len(rnn_limit_rings_of_best_estimation)):
            # 判断 rnn_limit_rings_of_best_estimation[i] 是否为空
            if rnn_limit_rings_of_best_estimation[i].shape[0] == 0:
                # 加入一个 128 的 nan 向量
                rnn_limit_rings_of_best_estimation_center.append(np.full((128,), 0))
            else:
                rnn_limit_rings_of_best_estimation_center.append(np.mean(rnn_limit_rings_of_best_estimation[i], axis=(0,1)))
        rnn_limit_rings_of_best_estimation_center = np.array(rnn_limit_rings_of_best_estimation_center)
        print("rnn_limit_rings_of_best_estimation_center.shape: ", rnn_limit_rings_of_best_estimation_center.shape)

        file_name = "obs_data_" + nn_type + "_" + str(seq_len) + "_" + str(redundancy) + "_" + str(diverse_set_capacity) + ".npz"
        obs_file = np.load("./logs/" + file_name)
        diverse_set_trajectoies = obs_file["diverse_set_trajectoies"]
        print("diverse_set_trajectoies.shape: ", diverse_set_trajectoies.shape)

        return rnn_limit_rings_of_best_estimation_center, diverse_set_trajectoies, rnn_limit_rings_of_best_estimation
    
    configs = [

        [nn_type, 5, 1, 400],
        [nn_type, 6, 1, 400],
        [nn_type, 7, 1, 400],
        [nn_type, 8, 1, 400],
        [nn_type, 9, 1, 400],
        [nn_type, 10, 1, 400],
        [nn_type, 11, 1, 400],
        [nn_type, 12, 1, 400],
        [nn_type, 13, 1, 400],
        [nn_type, 14, 1, 400],
        
        ]

    rnn_limit_rings_of_best_estimation_centers = []
    rnn_limit_rings_of_best_estimation_centers_0 = []
    ring_lengths = []
    diverse_set_trajectoies = []
    raw_limit_rings_of_best_estimation = []
    for i in range(len(configs)):
        _rnn_limit_rings_of_best_estimation_centers, dts, rnn_limit_rings_of_best_estimation = load_data_and_compute(configs[i][0], configs[i][1], configs[i][2], configs[i][3])
        rnn_limit_rings_of_best_estimation_centers.append(_rnn_limit_rings_of_best_estimation_centers)
        if i == 2:
            rnn_limit_rings_of_best_estimation_centers_0 = _rnn_limit_rings_of_best_estimation_centers.copy()
        diverse_set_trajectoies.append(dts)
        ring_length = configs[i][1]
        data_cap = _rnn_limit_rings_of_best_estimation_centers.shape[0]
        ring_length_ = np.array([ring_length for i in range(data_cap)])
        ring_lengths.append(ring_length_)

        raw_limit_rings_of_best_estimation.append(rnn_limit_rings_of_best_estimation)

    ring_lengths = np.array(ring_lengths)
    ring_lengths = ring_lengths.reshape(ring_lengths.shape[0]*ring_lengths.shape[1])
    print(ring_lengths)

    diverse_set_trajectoies_mat = []
    for i in range(len(diverse_set_trajectoies)):
        length_aligned_trj = preprocess(diverse_set_trajectoies[i], configs[-1][1])
        diverse_set_trajectoies_mat.append(length_aligned_trj)
        # print("diverse_set_trajectoies_mat[i].shape: ", diverse_set_trajectoies_mat[i].shape)
    diverse_set_trajectoies_mat = np.concatenate(diverse_set_trajectoies_mat, axis=0)
    print("diverse_set_trajectoies_mat.shape: ", diverse_set_trajectoies_mat.shape)

    diverse_set_trajectoies_mat_linear = diverse_set_trajectoies_mat.reshape(diverse_set_trajectoies_mat.shape[0], diverse_set_trajectoies_mat.shape[1]*diverse_set_trajectoies_mat.shape[2])
    print("diverse_set_trajectoies_mat_linear.shape: ", diverse_set_trajectoies_mat_linear.shape)

    # 将 rnn_limit_rings_of_best_estimation_centers 所有元素拼接起来
    rnn_limit_rings_of_best_estimation_center_mat = np.concatenate(rnn_limit_rings_of_best_estimation_centers, axis=0)
    print("rnn_limit_rings_of_best_estimation_center_mat.shape: ", rnn_limit_rings_of_best_estimation_center_mat.shape)

    # 对 rnn_limit_rings_of_best_estimation_center_mat 进行 PCA
    pca = PCA()
    pca.fit(rnn_limit_rings_of_best_estimation_center_mat)
    rnn_limit_rings_of_best_estimation_center_mat_pca = pca.transform(rnn_limit_rings_of_best_estimation_center_mat)
    print("rnn_limit_rings_of_best_estimation_center_mat_pca.shape: ", rnn_limit_rings_of_best_estimation_center_mat_pca.shape)

    # 计算角度映射
    rnn_limit_rings_of_best_estimation_center_mat_pca_2d = rnn_limit_rings_of_best_estimation_center_mat_pca[:, :2]
    # 计算 rnn_limit_rings_of_best_estimation_center_mat_pca_3d 中每个点相对于中心点的角度
    rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles = []
    for i in range(rnn_limit_rings_of_best_estimation_center_mat_pca_2d.shape[0]):
        rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles.append(np.arctan2(rnn_limit_rings_of_best_estimation_center_mat_pca_2d[i,1], rnn_limit_rings_of_best_estimation_center_mat_pca_2d[i,0]))
    rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles = np.array(rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles)
    # 将 rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles 转换到 [0, 2pi] 区间
    rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles = rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles - rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles.min()

    return copy.deepcopy(diverse_set_trajectoies), copy.deepcopy(rnn_limit_rings_of_best_estimation_center_mat), copy.deepcopy(diverse_set_trajectoies_mat_linear), copy.deepcopy(raw_limit_rings_of_best_estimation)

def sobol_sequence(size, dim, range_min=-1, range_max=1, epsilon=1e-6):
    # 创建Sobol采样器
    sampler = qmc.Sobol(d=dim, scramble=True)
    
    # 生成比需要的多一些的样本点，以便替换接近零的向量
    extra_samples = int(size * 0.1)  # 额外10%的样本
    total_samples = size + extra_samples
    
    # 生成[0, 1)范围内的样本
    sample = sampler.random(n=total_samples)
    
    # 将样本从[0, 1)映射到[range_min, range_max]
    sample_scaled = qmc.scale(sample, l_bounds=[range_min]*dim, u_bounds=[range_max]*dim)
    
    # 计算每个向量的范数
    norms = np.linalg.norm(sample_scaled, axis=1)
    
    # 找出非零向量（范数大于epsilon的向量）
    non_zero_vectors = norms > epsilon
    
    # 如果非零向量不够，可能需要生成更多样本
    if np.sum(non_zero_vectors) < size:
        return sobol_sequence(size, dim, range_min, range_max, epsilon)
    
    # 只保留非零向量，并取前size个
    result = sample_scaled[non_zero_vectors][:size]
    
    return result

def uniform_sphere(n_points, n_dim, radius=1):
    # 从标准正态分布生成点
    points = np.random.uniform(-1, 1, (n_points, n_dim))
    
    # 将点归一化到单位球面上
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    points = points / norms

    # 生成均匀分布的半径，范围从-1到1
    radii = np.random.uniform(-1, 1, n_points) #**(1.0/n_dim)
    
    # 将点缩放到对应半径
    points = points * radii[:, np.newaxis] * radius
    
    return points

if __name__ == "__main__":

    rpl_config = ReplayConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_pth", type=str, default=rpl_config.model_pth)
    parser.add_argument("--map_size", type=int, default=rpl_config.map_size)
    parser.add_argument("--task_pth", type=str, default=rpl_config.task_pth)
    parser.add_argument("--log_pth", type=str, default=rpl_config.log_pth)
    parser.add_argument("--nn_size", type=int, default=rpl_config.nn_size)
    parser.add_argument("--nn_type", type=str, default=rpl_config.nn_type)
    parser.add_argument("--show_kf", type=str, default=rpl_config.show_kf)
    parser.add_argument("--visualization", type=str, default=rpl_config.visualization)
    parser.add_argument("--video_output", type=str, default=rpl_config.video_output)
    parser.add_argument("--life_duration", type=int, default=rpl_config.life_duration)

    args = parser.parse_args()

    rpl_config.model_pth = args.model_pth
    rpl_config.map_size = args.map_size
    rpl_config.task_pth = args.task_pth
    rpl_config.log_pth = args.log_pth
    rpl_config.nn_size = args.nn_size
    rpl_config.nn_type = args.nn_type
    rpl_config.show_kf = args.show_kf
    rpl_config.visualization = args.visualization
    rpl_config.video_output = args.video_output
    rpl_config.life_duration = args.life_duration

    ridge_images_pca_grouped, configs, ridge_images = compute_trajectory_manifold()
    diverse_set_trajectoies, rnn_limit_rings_of_best_estimation_center_mat, diverse_set_trajectoies_mat_linear, raw_limit_rings_of_best_estimation = compute_policyring_manifold()

    """ load model
    """
    params = load_weights(rpl_config.model_pth)
    
    """ create agent
    """
    if rpl_config.nn_type == "vanilla":
        model = RNN(hidden_dims = rpl_config.nn_size)
    elif rpl_config.nn_type == "gru":
        model = GRU(hidden_dims = rpl_config.nn_size)

    # check if param fits the agent
    if rpl_config.nn_type == "vanilla":
        assert params["params"]["Dense_0"]["kernel"].shape[0] == rpl_config.nn_size + 10

    # get elements of params
    tree_leaves = jax.tree_util.tree_leaves(params)
    for i in range(len(tree_leaves)):
        print("shape of leaf ", i, ": ", tree_leaves[i].shape)

    if rpl_config.nn_type == "vanilla":
        W_A = tree_leaves[3]
    elif rpl_config.nn_type == "gru":
        W_A = tree_leaves[1]
    print("W_A.shape: ", W_A.shape)

    # # 设置随机种子以确保结果可重现
    # np.random.seed(42)

    test_dimention = 128

    # 1. 创建一个128x4的随机正交矩阵W_A
    def generate_orthogonal_matrix(n_rows, n_cols):
        # 首先生成一个随机矩阵
        random_matrix = np.random.uniform(-1, 1, (n_rows, n_cols))
        
        # 使用 Gram-Schmidt 正交化过程
        Q, R = np.linalg.qr(random_matrix)
        
        # 确保每列的范数为1
        Q = Q[:, :n_cols]
        
        # 缩放每列以确保值在 [-1, 1] 范围内
        max_abs_values = np.max(np.abs(Q), axis=0)
        Q = Q / max_abs_values
        
        return Q

    # 生成 W_A 矩阵
    W_A = generate_orthogonal_matrix(test_dimention, 4)
    print("W_A.shape: ", W_A.shape)

    # 2. 定义判别函数F_A
    def F_A(x, threshold=0.1):
        projected = np.tanh(x @ W_A)  # 投影并应用tanh激活函数
        max_value = np.max(projected)
        max_index = np.argmax(projected)
        
        if max_value > threshold:
            return max_index  # 返回最大值对应的动作索引
        else:
            return -1  # 返回-1表示空动作

    # 3. 生成数据点的函数
    def generate_data_points(num_points, target_action, W_A, batch_size=10000):
        data_points = []
        total_generated = 0
        
        while total_generated < num_points:

            # 生成一批随机128维向量
            # batch = np.random.uniform(-1, 1, (batch_size, test_dimention))
            # batch = sobol_sequence(batch_size, test_dimention)
            batch = uniform_sphere(batch_size, test_dimention)
            
            # 批量应用判别函数
            projected = np.tanh(batch @ W_A)
            max_values = np.max(projected, axis=1)
            max_indices = np.argmax(projected, axis=1)
            
            # 筛选出符合条件的数据点
            mask = (max_values > 0.1) & (max_indices == target_action)
            valid_points = batch[mask]
            
            # 添加有效的数据点
            data_points.append(valid_points)
            total_generated += len(valid_points)
            
            # 打印进度
            print(f"Generated {total_generated}/{num_points} points", end='\r')
        
        # 合并所有数据点并截断到所需数量
        all_points = np.concatenate(data_points)
        return all_points[:num_points]
        
    # 4. 为每种动作生成10000个数据点
    actions = ['A', 'B', 'C', 'D']
    data_points = {}
    num_points = 1000000

    for i, action in enumerate(actions):
        data_points[action] = generate_data_points(num_points, i, W_A)
        print(f"Generated {len(data_points[action])} data points for action {action}")

    # 打印一些统计信息
    for action in actions:
        projected = np.tanh(data_points[action] @ W_A)
        print("\nshape of projected: ", projected.shape)
        print(f"Action {action} statistics:")
        print(f"Mean: {np.mean(projected, axis=0)}")
        print(f"Std: {np.std(projected, axis=0)}")
        print(f"Min: {np.min(projected, axis=0)}")
        print(f"Max: {np.max(projected, axis=0)}")

    def A(x0, x1):
        delta = x1 - x0

        if delta[0] == 0 and delta[1] == 0:
            return -1
        elif delta[0] == 0 and delta[1] == 1:
            return "up"
        elif delta[0] == 1 and delta[1] == 0:
            return "right"
        elif delta[0] == 0 and delta[1] == -1:
            return "down"
        elif delta[0] == -1 and delta[1] == 0:
            return "left"
        
    """
    F_A 与动作的匹配关系：
    A-0: up
    B-1: down
    C-2: right
    D-3: left
    """

    action_dict = { "up": 'A', "down": 'B', "right": 'C', "left": 'D' }

    for i in range(len(diverse_set_trajectoies)):
        print("diverse_set_trajectoies[i].shape: ", diverse_set_trajectoies[i].shape)

    # 对每一条轨迹，计算 A 序列
    A_sequences = []
    for i in range(len(diverse_set_trajectoies)):
        progress_bar(i, len(diverse_set_trajectoies))
        A_sequences_of_len_i = []
        for j in range(diverse_set_trajectoies[i].shape[0]):
            A_sequence = []
            for k in range(diverse_set_trajectoies[i].shape[1]-1):
                A_sequence.append(A(diverse_set_trajectoies[i][j,k], diverse_set_trajectoies[i][j,k+1]))
            A_sequences_of_len_i.append(A_sequence)
        A_sequences_of_len_i = np.array(A_sequences_of_len_i)
        print("A_sequences_of_len_i.shape: ", A_sequences_of_len_i.shape)
        # print(A_sequences_of_len_i)
        A_sequences.append(A_sequences_of_len_i)

    # 采样神经空间无约束轨迹(仅有 W_A 的线性约束)
    num_samples = 100
    neural_space_unconstrained_trajectories = []
    for i in range(len(A_sequences)):
        progress_bar(i, len(A_sequences))
        neural_space_unconstrained_trajectory = []
        for geo_id in range(A_sequences[i].shape[0]):
            A_sequence = A_sequences[i][geo_id]
            neural_space_unconstrained_trajectory_geoid = []
            for n in range(num_samples):
                for a in A_sequence:
                    # 产生一个 0-num_points 之间的整数
                    point_id_rnd = np.random.randint(0, num_points)
                    x = data_points[action_dict[a]][point_id_rnd]
                    neural_space_unconstrained_trajectory_geoid.append(x)
            neural_space_unconstrained_trajectory_geoid = np.array(neural_space_unconstrained_trajectory_geoid)
            neural_space_unconstrained_trajectory.append(neural_space_unconstrained_trajectory_geoid)
        neural_space_unconstrained_trajectory = np.array(neural_space_unconstrained_trajectory)
        neural_space_unconstrained_trajectories.append(neural_space_unconstrained_trajectory)

    for i in range(len(neural_space_unconstrained_trajectories)):
        print("neural_space_unconstrained_trajectories[i].shape: ", neural_space_unconstrained_trajectories[i].shape)
    
    neural_space_unconstrained_trajectories_mean = []
    for i in range(len(neural_space_unconstrained_trajectories)):
        neural_space_unconstrained_trajectories_mean.append(np.mean(neural_space_unconstrained_trajectories[i], axis=1))
    neural_space_unconstrained_trajectories_mean = np.array(neural_space_unconstrained_trajectories_mean)
    # 合并前两个维度
    neural_space_unconstrained_trajectories_mean = neural_space_unconstrained_trajectories_mean.reshape(neural_space_unconstrained_trajectories_mean.shape[0]*neural_space_unconstrained_trajectories_mean.shape[1], neural_space_unconstrained_trajectories_mean.shape[2])
    print("neural_space_unconstrained_trajectories_mean.shape: ", neural_space_unconstrained_trajectories_mean.shape)

    train_view_1 = neural_space_unconstrained_trajectories_mean
    train_view_2 = ridge_images

    # 计算 neural_space_unconstrained_trajectories_mean 和 ridge_images 各自的距离矩阵
    ridge_images_dist_mat = squareform(pdist(ridge_images, 'euclidean'))
    rnn_limit_rings_of_best_estimation_center_mat_dist_mat = squareform(pdist(neural_space_unconstrained_trajectories_mean, 'euclidean'))

    def del_diag(matrix):
        new_matrix = np.zeros((matrix.shape[0], matrix.shape[1] - 1))
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if i != j:
                    new_matrix[i, j if j < i else j - 1] = matrix[i, j]
        return new_matrix

    ridge_images_dist_mat = del_diag(ridge_images_dist_mat)
    rnn_limit_rings_of_best_estimation_center_mat_dist_mat = del_diag(rnn_limit_rings_of_best_estimation_center_mat_dist_mat)

    print("shape of ridge_images_dist_mat: ", ridge_images_dist_mat.shape)
    print("shape of rnn_limit_rings_of_best_estimation_center_mat_dist_mat: ", rnn_limit_rings_of_best_estimation_center_mat_dist_mat.shape)

    # 计算两个距离矩阵的 pearson 相关系数
    ridge_images_dist_mat_vector = ridge_images_dist_mat.reshape(-1)
    rnn_limit_rings_of_best_estimation_center_mat_dist_mat_vector = rnn_limit_rings_of_best_estimation_center_mat_dist_mat.reshape(-1)

    corr, _  = pearsonr(ridge_images_dist_mat_vector, rnn_limit_rings_of_best_estimation_center_mat_dist_mat_vector)
    print("pearson_R of dist matrix: ", corr)

    # 将两个距离矩阵绘制成图像，并且在图像左侧用红色字体标注 pearson 相关系数
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].imshow(ridge_images_dist_mat, cmap='viridis')
    ax[0].set_title("Ridge Images Distance Matrix")
    ax[1].imshow(rnn_limit_rings_of_best_estimation_center_mat_dist_mat, cmap='viridis')
    ax[1].set_title("Neural Space Unconstrained Trajectories Distance Matrix")
    ax[0].text(-0.2, 0.3, f"pearson_R: {corr:.5f}", color='red', ha='center', va='center',fontweight='bold', fontsize=12, transform=ax[0].transAxes)
    plt.show()


    # 对 train_view_1/2 进行 pca
    pca1 = PCA()
    pca1.fit(train_view_1)
    train_view_1 = pca1.transform(train_view_1)
    pca2 = PCA()
    pca2.fit(train_view_2)
    train_view_2 = pca2.transform(train_view_2)

    # using CCA from article 'Preserved neural dynamics across animals performing similar behaviour'
    A, B, r, U, V = canoncorr(train_view_1, train_view_2, fullReturn=True)
    print(A.shape, B.shape, r.shape, U.shape, V.shape)

    scores = r[:10]
    
    # 绘制 scores 的棒棒糖图
    plot_lollipop(scores, title="Canonical Correlation Analysis (CCA) of Ridge Representation and Action Constriant Manifolds "+' ('+args.nn_type+')', xlabel="Canonical mode", ylabel="Correlation", figsize=(12, 6))

    print("scores: ", scores)
    
    # 保存CCA相关性数据到logs目录
    np.save(f"./logs/cca_scores_{args.nn_type}.npy", scores)
    print(f"CCA scores saved to ./logs/cca_scores_{args.nn_type}.npy")

    RI_ccs = B.T    # ridge_images
    print("RI_ccs.shape: ", RI_ccs.shape)
    NM_ccs = A.T    # neural_manifold
    print("NM_ccs.shape: ", NM_ccs.shape)

    # train_view_1 是 neural_manifold 经过 PCA 之后的数据，形状为 (4000, 128)
    # 现在需要计算这 4000 个128维点，在 NM_ccs（形状为(128, 128)） 每一个行向量上投影的 variance，由此得到 128 个 variance
    # 用于计算每个维度的 variance
    variances = np.var(np.dot(train_view_1, NM_ccs), axis=0)
    variance_ratio_CCs = variances / np.sum(variances)

    # 计算 variance_ratio_CCs 与 r 中每个元素相乘之后求和的值
    print("sum of variance_ratio_CCs * r: ", np.sum(variance_ratio_CCs * r))

    # RI_ccs = B.T
    # print("RI_ccs.shape: ", RI_ccs.shape)

    # # RI_ccs 是一个 128x441 的矩阵，每一行是一个模式
    # # 现在需要把所有的模式，绘制成曲线，每一条曲线代表一个模式，画到同一个画面中
    # for i in range(RI_ccs.shape[0]):
    #     plt.plot(RI_ccs[i], label="mode "+str(i))
    # plt.show()

    # for i in range(100):
    #     # 随机取两个模式，计算它们的点积
    #     idx1 = np.random.randint(0, 128)
    #     idx2 = np.random.randint(0, 128)
    #     dot_product = np.dot(RI_ccs[idx1], RI_ccs[idx2])
    #     print(f"mode {idx1} and mode {idx2} dot product: {dot_product}")

    # 可视化前10个模式
    for i in range(2):

        cm1, cm2, cm3 = i * 3, i * 3 + 1, i * 3 + 2

        # 将 U 和 V 绘制到两个并排的 3D 图中，并且通过实现鼠标交互函数来同步两个图的旋转
        fig = plt.figure()
        ax1 = fig.add_subplot(121, projection='3d')
        ax2 = fig.add_subplot(122, projection='3d')

        # 定义鼠标事件处理函数
        def on_mouse_event(event):
            if event.inaxes == ax1:
                # 如果事件发生在ax1中，更新ax2的视角
                ax2.view_init(elev=ax1.elev, azim=ax1.azim)
            elif event.inaxes == ax2:
                # 如果事件发生在ax2中，更新ax1的视角
                ax1.view_init(elev=ax2.elev, azim=ax2.azim)
            fig.canvas.draw()
        # 绑定鼠标事件处理函数
        fig.canvas.mpl_connect('motion_notify_event', on_mouse_event)

        ax1.scatter(U[:, cm1], U[:, cm2], U[:, cm3], c='r', marker='o')
        ax2.scatter(V[:, cm1], V[:, cm2], V[:, cm3], c='b', marker='o')
        # ax1 的标题为 neural dynamics
        ax1.set_title('Neural Dynamics')
        # ax2 的标题为 solution structure
        ax2.set_title('Solution Structure')

        ax1.set_xlabel(f'Canonical mode {cm1}')
        ax1.set_ylabel(f'Canonical mode {cm2}')
        ax1.set_zlabel(f'Canonical mode {cm3}')
        ax2.set_xlabel(f'Canonical mode {cm1}')
        ax2.set_ylabel(f'Canonical mode {cm2}')
        ax2.set_zlabel(f'Canonical mode {cm3}')

        # 设置两个 view 为 top-down 视角
        ax1.view_init(elev=90, azim=0)
        ax2.view_init(elev=90, azim=0)

        plt.show()

    # 仅保留高度相关的前10个模式
    U = U[:, :10]
    V = V[:, :10]
        
    # 对 U和V 进行分组
    U_grouped = []
    V_grouped = []
    for j in range(10):
        start = j * (U.shape[0]//10)
        end = (j+1) * (U.shape[0]//10)
        U_grouped.append(U[start:end])
        V_grouped.append(V[start:end])
    U_grouped = np.array(U_grouped)
    V_grouped = np.array(V_grouped)

    def neighborhood_average(grouped_data, n_neighbors=50):
        result = []
        for group in grouped_data:
            # 使用 NearestNeighbors 找到每个点的最近邻
            nn = NearestNeighbors(n_neighbors=n_neighbors+1, metric='euclidean')
            nn.fit(group)
            distances, indices = nn.kneighbors(group)
            
            # 计算每个点的邻域平均值
            averaged_group = np.array([
                np.mean(group[indices[i][1:]], axis=0)  # 排除自身，取后面10个邻居
                for i in range(len(group))
            ])
            
            result.append(averaged_group)
        
        return np.array(result)

    # 使用示例
    U_grouped_averaged = neighborhood_average(U_grouped)
    V_grouped_averaged = neighborhood_average(V_grouped)

    colors = []
    # 指定随机种子为100
    np.random.seed(100)
    for i in range(15):
        colors.append(np.random.rand(3))

    for i in range(2):

        cm1, cm2, cm3 = i * 3, i * 3 + 1, i * 3 + 2

        # 将 U 和 V 绘制到两个并排的 3D 图中，并且通过实现鼠标交互函数来同步两个图的旋转
        fig = plt.figure()
        ax1 = fig.add_subplot(121, projection='3d')
        ax2 = fig.add_subplot(122, projection='3d')

        # 定义鼠标事件处理函数
        def on_mouse_event(event):
            if event.inaxes == ax1:
                # 如果事件发生在ax1中，更新ax2的视角
                ax2.view_init(elev=ax1.elev, azim=ax1.azim)
            elif event.inaxes == ax2:
                # 如果事件发生在ax2中，更新ax1的视角
                ax1.view_init(elev=ax2.elev, azim=ax2.azim)
            fig.canvas.draw()
        # 绑定鼠标事件处理函数
        fig.canvas.mpl_connect('motion_notify_event', on_mouse_event)

        for j in range(10):
            ax1.scatter(U_grouped_averaged[j][:, cm1], U_grouped_averaged[j][:, cm2], U_grouped_averaged[j][:, cm3], c=colors[j], marker='o')
            ax2.scatter(V_grouped_averaged[j][:, cm1], V_grouped_averaged[j][:, cm2], V_grouped_averaged[j][:, cm3], c=colors[j], marker='o')

        # ax1 的标题为 neural dynamics
        ax1.set_title('Neural Dynamics')
        # ax2 的标题为 solution structure
        ax2.set_title('Solution Structure')

        ax1.set_xlabel(f'Canonical mode {cm1}')
        ax1.set_ylabel(f'Canonical mode {cm2}')
        ax1.set_zlabel(f'Canonical mode {cm3}')
        ax2.set_xlabel(f'Canonical mode {cm1}')
        ax2.set_ylabel(f'Canonical mode {cm2}')
        ax2.set_zlabel(f'Canonical mode {cm3}')

        # 设置两个 view 为 top-down 视角
        ax1.view_init(elev=90, azim=0)
        ax2.view_init(elev=90, azim=0)

        plt.show()

    # 统计 U_grouped_averaged 的前三个维度，每组向量的平均模长
    U_grouped_averaged = U_grouped_averaged[:, :, :3]

    norms1 = []
    for i in range(U_grouped_averaged.shape[0]):
        _norms = []
        for j in range(U_grouped_averaged.shape[1]):
            _norms.append(np.linalg.norm(U_grouped_averaged[i,j]))
        norms_mean = np.mean(_norms)
        norms1.append(norms_mean)
    norms1 = np.array(norms1)
    print("norms: ", norms1)
    print("shape of norms: ", norms1.shape)

    V_grouped_averaged = V_grouped_averaged[:, :, :3]

    norms2 = []
    for i in range(V_grouped_averaged.shape[0]):
        _norms = []
        for j in range(V_grouped_averaged.shape[1]):
            _norms.append(np.linalg.norm(V_grouped_averaged[i,j]))
        norms_mean = np.mean(_norms)
        norms2.append(norms_mean)
    norms2 = np.array(norms2)
    print("norms: ", norms2)
    print("shape of norms: ", norms2.shape)

    # 计算 norms1 和 norms2 的 pearson 相关系数
    corr, _  = pearsonr(norms1, norms2)
    print("pearson_R of norms: ", corr)

    # 绘制成棒棒糖图
    plot_double_lollipop(norms1, norms2, corr, 
                         label1="Average Norm of Groups in Neural Structure", 
                         label2="Average Norm of Groups in Solution Structure", 
                         title="Average Norm of Groups in Neural Dynamics and Solution Structure"+' ('+args.nn_type+')', 
                         xlabel="Length", 
                         ylabel="Norm", 
                         figsize=(12, 6), 
                         y_lim=(0, max(np.max(norms1), np.max(norms2))*1.1))

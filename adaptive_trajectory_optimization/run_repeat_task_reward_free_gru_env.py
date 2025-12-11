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

from collections import defaultdict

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
import seaborn as sns
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

import numpy as np
from scipy.linalg import qr, svd, inv
import logging

from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr

from sklearn.neighbors import NearestNeighbors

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


def plot_double_lollipop(scores1, scores2, label1="Series 1", label2="Series 2", title="Double Lollipop Plot of Scores", xlabel="Index", ylabel="Score", figsize=(12, 6), y_lim=(0, 1.1)):
    """
    绘制两个带连线和数值标注的棒棒糖图，数值保留两位小数，x轴标签从1开始，并显示Pearson相关系数
    
    参数:
    scores1, scores2 : list 或 numpy array
        要绘制的两组数据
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

def render(grid, state, goal, valid = True):
        
        state_x = int(state[0])
        state_y = int(state[1])

        food_x = int(goal[0])
        food_y = int(goal[1])

        grid_size_display = 20
        width, height = grid.shape[0], grid.shape[1]
        img = np.zeros((width * grid_size_display, height * grid_size_display, 3), np.uint8)
        
        for j in range(width):
            for i in range(height):
                if grid[j,i] == 1:
                    cv2.rectangle(img, (i * grid_size_display, j * grid_size_display), (i * grid_size_display + grid_size_display, j * grid_size_display + grid_size_display), (255, 255, 255), -1)
                    # draw border with color(100,100,100)
                    cv2.rectangle(img, (i * grid_size_display, j * grid_size_display), (i * grid_size_display + grid_size_display, j * grid_size_display + grid_size_display), (100, 100, 100), 1)
                else:
                    cv2.rectangle(img, (i * grid_size_display, j * grid_size_display), (i * grid_size_display + grid_size_display, j * grid_size_display + grid_size_display), (0, 0, 0), -1)
                    # draw border with color(100,100,100)
                    cv2.rectangle(img, (i * grid_size_display, j * grid_size_display), (i * grid_size_display + grid_size_display, j * grid_size_display + grid_size_display), (100, 100, 100), 1)
                if j == state_x and i == state_y:
                    cv2.circle(img, (i * grid_size_display + int(grid_size_display/2), j * grid_size_display + int(grid_size_display/2)), 7, (0, 0, 255), -1, cv2.LINE_AA)
        
        # put with a dot on food position
        cv2.circle(img, (food_y * grid_size_display + grid_size_display//2, food_x * grid_size_display + grid_size_display//2), 7, (0,100,0), -1, cv2.LINE_AA)

        # put with a dot on food position
        cv2.circle(img, (food_y * grid_size_display + grid_size_display//2, food_x * grid_size_display + grid_size_display//2), 7, (0,100,0), -1, cv2.LINE_AA)

        if not valid:
            # draw a big red cross
            cv2.line(img, (0, 0), (img.shape[1], img.shape[0]), (0, 0, 255), 5, cv2.LINE_AA)
            cv2.line(img, (0, img.shape[0]), (img.shape[1], 0), (0, 0, 255), 5, cv2.LINE_AA)
            cv2.putText(img, "invalid map", (int(img.shape[1]/2) - 100, int(img.shape[0]/2)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 3, cv2.LINE_AA)
            cv2.putText(img, "invalid map", (int(img.shape[1]/2) - 100, int(img.shape[0]/2)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 0, 0), 2, cv2.LINE_AA)
        return img

event_type = ""
event_x = 0
event_y = 0

def run_editor(landscape, state, goal, map_size=12):

    global event_type, event_x, event_y

    # define mouse callback function
    def input_cb(event,x,y,flags,param):
        global event_type, event_x, event_y
        if event == cv2.EVENT_MBUTTONUP:
            event_x = x
            event_y = y
            event_type = "flip_space"
        elif event == cv2.EVENT_LBUTTONUP:
            event_x = x
            event_y = y
            event_type = "set_start"
        elif event == cv2.EVENT_RBUTTONUP:
            event_x = x
            event_y = y
            event_type = "set_goal"

    cv2.namedWindow("img", cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback("img", input_cb)

    grid = np.array(landscape).reshape(map_size, map_size).transpose()
    valid = True
    grid_size_display = 20

    while True:

        if event_type == "flip_space":
            grid[event_y//grid_size_display, event_x//grid_size_display] = 1 - grid[event_y//grid_size_display, event_x//grid_size_display]
            event_type = "flip_space_done"

        num_labels, labels, stats, centroids, num_freespace, landscape_img = check_num_labels(grid, map_size, map_size)
        non_zeros = np.count_nonzero(landscape)
        if not (num_labels == 2 and non_zeros >= 5):
            valid = False
        else:
            valid = True
        
        img = render(grid, state, goal, valid)
        cv2.imshow("img", img)
        k = cv2.waitKey(1)
        if k == ord('q'):
            break
        elif k == ord('r'):
            grid = np.array(landscape).reshape(map_size, map_size).transpose()
    
    grid_ = grid.transpose()
    grid_ = grid_.reshape(map_size*map_size).tolist()
    return grid_

def preprocess(trjs, max_length):
    processed_trjs = []
    for i in range(len(trjs)):
        trj = np.array(trjs[i])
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

def main():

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

    # load all tasks in the dir "./data/adaptive_trajectory_optimization/task_envs/" using load_task()
    landscapes, states, goals = [], [], []
    dir_path = "./data/adaptive_trajectory_optimization/task_envs_gru_server/"
    file_list = os.listdir(dir_path)
    file_count = len(file_list)
    for tt in range(file_count):
        progress_bar(tt, file_count)
        # get complete path
        task_pth = dir_path + "task_" + str(tt) + ".json"
        landscape, state, goal = load_task(task_pth, display=False)

        # print(task_pth)

        # if len(landscapes) <= 20:
        landscapes.append(landscape)
        states.append(state)
        goals.append(goal)

    states = jnp.array(states)
    goals = jnp.array(goals)

    print("shape of states: ", states.shape)
    print("shape of goals: ", goals.shape)

    """ load model
    """
    params = load_weights(rpl_config.model_pth)
    # # 定义一个函数，用于生成随机权重
    # def init_weights_r(key, shape):
    #     return jax.random.normal(key, shape)
    # # 生成一个随机的 PRNGKey
    # # key = jax.random.PRNGKey(np.random.randint(0, 1000))
    # key = jax.random.PRNGKey(4512)
    # # 使用 tree_map 遍历 params 对象，并使用 init_weights 函数生成随机权重
    # random_params = jax.tree_map(lambda x: init_weights_r(key, x.shape), params)
    # params = random_params

    # get elements of params
    tree_leaves = jax.tree_util.tree_leaves(params)
    for i in range(len(tree_leaves)):
        print("shape of leaf ", i, ": ", tree_leaves[i].shape)
    
    """ create agent
    """
    if rpl_config.nn_type == "vanilla":
        model = RNN(hidden_dims = rpl_config.nn_size)
    elif rpl_config.nn_type == "gru":
        model = GRU(hidden_dims = rpl_config.nn_size)

    # check if param fits the agent
    if rpl_config.nn_type == "vanilla":
        assert params["params"]["Dense_0"]["kernel"].shape[0] == rpl_config.nn_size + 10

    """ create grid env
    """
    start_time = time.time()

    # '''empty space test
    # '''
    # blank_space = [1 for _ in range(12*12)]
    # # make borders
    # for i in range(12):
    #     blank_space[i] = 0
    #     blank_space[11*12 + i] = 0
    #     blank_space[i*12] = 0
    #     blank_space[i*12 + 11] = 0
    # ''' create a batch of empty landscapes
    # '''
    # for i in range(len(landscapes)):
    #     landscapes[i] = blank_space

    GE = GridEnv(landscapes = landscapes, width = 12, height = 12, num_envs_per_landscape = 1, reward_free=False)
    GE.reset()
    print("time taken to create envs: ", time.time() - start_time)

    # set states of GE
    GE.batched_states = states.copy()
    # set goals of GE
    GE.batched_goals = goals.copy()
    GE.init_batched_states, GE.init_batched_goals = jnp.copy(GE.batched_states), jnp.copy(GE.batched_goals)
    GE.batched_goal_reached = batch_compute_goal_reached(GE.batched_states, GE.batched_goals)
    GE.last_batched_goal_reached = jnp.copy(GE.batched_goal_reached)
    GE.concat_obs = get_ideal_obs_vmap(GE.batched_envs, GE.batched_states, GE.batched_goals, GE.last_batched_goal_reached)
    concat_obs = GE.concat_obs

    rnn_state = model.initial_state(GE.num_envs)
    step_count = 0
    trajectories = []
    goal_record = []
    actions = []

    rnn_trajectories = []

    for t in range(rpl_config.life_duration):

        progress_bar(t, rpl_config.life_duration)

        step_count += 1

        """ model forward and step the env
        """
        rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
        batched_actions = get_action_vmap(y1)
        batched_goal_reached, concat_obs = GE.step(batched_actions, reset=True)

        trajectories.append(np.array(GE.batched_states))
        goal_record.append(batched_goal_reached)
        actions.append(np.array(batched_actions))
        rnn_trajectories.append(np.array(rnn_state))

        # img = GE.render(4699)
        # cv2.imshow("img", img)
        # cv2.waitKey(1)

    print("shape of trajectories: ", np.array(trajectories).shape)
    print("shape of goal_record: ", np.array(goal_record).shape)
    print("shape of rnn_state: ", rnn_state.shape)

    trajectories = jnp.transpose(np.array(trajectories), (1, 0, 2))
    print("shape of trajectories: ", trajectories.shape)
    
    # switch the dimension1 and dimension2 of goal_record
    goal_record = np.array(goal_record).T
    print("shape of goal_record: ", goal_record.shape)
    actions = np.array(actions).T
    print("shape of actions: ", actions.shape)

    rnn_trajectories = np.transpose(np.array(rnn_trajectories), (1, 0, 2))
    print("shape of rnn_trajectories: ", rnn_trajectories.shape)

    start_positions = GE.init_batched_states
    goal_positions = GE.init_batched_goals

    print("shape of starts: ", start_positions.shape)
    print("shape of goals: ", goal_positions.shape)

    # 生成 goal_record、trajectories 的倒序版本
    goal_reached_reverse = goal_record[:, ::-1]
    trajectories_reverse = trajectories[:, ::-1]
    rnn_trajectories_reverse = rnn_trajectories[:, ::-1]
    final_traj_list = []
    final_rnn_trajectories_list = []

    print("shape of goal_reached_reverse: ", goal_reached_reverse.shape)
    print("shape of trajectories_reverse: ", trajectories_reverse.shape)

    # 提取所有轨迹的最后一个完整周期的轨迹
    print("extracting final trajectories...")
    for i in range(trajectories_reverse.shape[0]):
        progress_bar(i, trajectories_reverse.shape[0])
        # 找到最后一次 goal（包含） 到前一次 goal的下一步（包含）之间的轨迹
        last_goal = 0
        second_last_goal = 0
        for j in range(goal_reached_reverse.shape[1]):
            if goal_reached_reverse[i,j] == True:
                last_goal = j
                break
        for j in range(last_goal+1, goal_reached_reverse.shape[1]):
            if goal_reached_reverse[i,j] == True:
                second_last_goal = j
                break
        # 提取最终轨迹
        final_traj_reverse = trajectories_reverse[i,last_goal:second_last_goal]
        final_traj = final_traj_reverse[::-1]
        final_traj_list.append(final_traj)

        # 提取 rnn 最终轨迹
        final_rnn_traj_reverse = rnn_trajectories_reverse[i,last_goal:second_last_goal]
        final_rnn_traj = final_rnn_traj_reverse[::-1]
        final_rnn_trajectories_list.append(final_rnn_traj)

    print("len of final_rnn_trajectories_list: ", len(final_rnn_trajectories_list))

    # 使用 vmap 计算所有任务的起点到终点的hamming距离
    @jit
    def compute_hamming_distance(start, goal):
        return jnp.sum(jnp.abs(start - goal), axis=-1)
    hamming_distance = compute_hamming_distance(start_positions, goal_positions)
    hamming_distance = np.array(hamming_distance)
    print("shape of hamming_distance: ", hamming_distance.shape)
    print(hamming_distance)

    def qc_single_goal_record(record, hamming_distance, log = False):

        # var_threshold = 10
        # optimization_scale = 2

        var_threshold = 0.5
        optimization_scale = 2

        redundancy_threshold = 1

        trial_len = 0
        trial_len_old = 0
        step_ = 0
        trial_len_var = 0
        first_trial_len = -1
        qc_pass = False
        for i in range(record.shape[0]):
            step_ += 1
            if record[i] == True:
                if first_trial_len == -1:
                    first_trial_len = step_
                trial_len = step_
                if log:
                    print("trial_len: ", trial_len)
                step_ = 0
                # compute the variance of trial_len
                trial_len_var = 0.9 * abs(trial_len - trial_len_old) + 0.1 * trial_len_var
                trial_len_old = trial_len
                if trial_len_var <= var_threshold and first_trial_len/trial_len >= optimization_scale and i >= rpl_config.life_duration-100 and trial_len <= 20 and abs(trial_len - hamming_distance) <= redundancy_threshold:
                    qc_pass = True
                else:
                    qc_pass = False
        if qc_pass:
            return True, trial_len_var
        else:
            return False, 100000
    
    # qc_test = qc_single_goal_record(goal_record[4699])
    # print("qc_test: ", qc_test)

    n_qc_pass = 0
    qc_pass = []
    qc_fail = []
    trial_len_vars = []
    print("goal_record.shape[0]: ", goal_record.shape[0])
    for i in range(goal_record.shape[0]):
        progress_bar(i, goal_record.shape[0])
        qc_true, trial_len_var = qc_single_goal_record(goal_record[i], hamming_distance[i])
        if qc_true:
            n_qc_pass += 1
            qc_pass.append(i)
            trial_len_vars.append(trial_len_var)
        else:
            qc_fail.append(i)
    
    print("shape of qc_pass: ", np.array(qc_pass).shape)
    print("shape of qc_fail: ", np.array(qc_fail).shape)

    final_traj_list_qc_pass = []
    final_rnn_trajectories_list_qc_pass = []
    for i in range(len(qc_pass)):
        progress_bar(i, len(qc_pass))
        final_traj_pass = final_traj_list[qc_pass[i]]
        final_traj_pass = final_traj_pass - final_traj_pass[0]
        final_traj_list_qc_pass.append(final_traj_pass)

        final_rnn_traj_pass = final_rnn_trajectories_list[qc_pass[i]]
        final_rnn_trajectories_list_qc_pass.append(final_rnn_traj_pass)

    print("len of final_traj_list_qc_pass: ", len(final_traj_list_qc_pass))
    print("len of final_rnn_trajectories_list_qc_pass: ", len(final_rnn_trajectories_list_qc_pass))

    # # 从 final_traj_list_qc_pass 随机选择8条轨迹，用 matplotlib 绘制到图像上，绘制成轨迹图
    # # 绘制成8张独立图像，横向4张，纵向2张，一起显示
    # fig, axs = plt.subplots(2, 4)
    # for i in range(2):
    #     for j in range(4):
    #         traj = final_traj_list_qc_pass[np.random.randint(0, len(final_traj_list_qc_pass))]
    #         axs[i,j].plot(traj[:,0], traj[:,1])
    #         # 设置坐标轴范围 -10到10
    #         axs[i,j].set_xlim(-10, 10)
    #         axs[i,j].set_ylim(-10, 10)
    # plt.show()

    # 对 final_traj_list_qc_pass 中的重复元素进行归类
    def find_all_grouped_trajectories(final_traj_list_qc_pass):
        # 使用 defaultdict 来存储轨迹及其索引列表
        trajectory_dict = defaultdict(list)
        
        # 遍历每条轨迹，并将其存入字典（作为字节序列）
        for index, traj in enumerate(final_traj_list_qc_pass):
            traj_bytes = traj.tobytes()  # 将 numpy array 转换为字节序列
            trajectory_dict[traj_bytes].append(index)
        
        # 输出所有轨迹的索引按相同轨迹进行聚合
        grouped_trajectories = list(trajectory_dict.values())
        
        return grouped_trajectories

    # final_traj_list_qc_pass1 = [[[1, 2], [3, 4]], [[1, 2], [3, 4]], [[5, 6]], [[7, 8], [9, 10]]]
    grouped_trajectories = find_all_grouped_trajectories(final_traj_list_qc_pass)
    print("len of find_all_grouped_trajectories: ", len(grouped_trajectories))
    # print(grouped_trajectories)

    # 计算 grouped_trajectories 中元素的平均数量
    grouped_trajectories_len = [len(group) for group in grouped_trajectories]
    grouped_trajectories_len = np.array(grouped_trajectories_len)
    print("mean of grouped_trajectories_len: ", np.mean(grouped_trajectories_len))


    # 计算岭图像
    typical_trajectories = []
    for i in range(len(grouped_trajectories)):
        typical_trajectories.append(final_traj_list_qc_pass[grouped_trajectories[i][0]])

    typical_trajectories = preprocess(typical_trajectories, max_length = 25)
    print("shape of typical_trajectories: ", typical_trajectories.shape)

    ridge_images = build_ridge_vmap(typical_trajectories)
    ridge_images = ridge_images.reshape(ridge_images.shape[0], ridge_images.shape[1] * ridge_images.shape[2])
    print("RIs.shape: ", ridge_images.shape)

    # 按照分组，从 final_rnn_trajectories_list_qc_pass 计算每一组 RNN 轨迹的重心
    rnn_trajectories_center = []
    for i in range(len(grouped_trajectories)):
        group = grouped_trajectories[i]
        group_rnn_trajectories = []
        for j in group:
            group_rnn_trajectories.append(final_rnn_trajectories_list_qc_pass[j])
        group_rnn_trajectories = np.array(group_rnn_trajectories)
        group_rnn_trajectories_center = np.mean(group_rnn_trajectories, axis=(0,1))
        rnn_trajectories_center.append(group_rnn_trajectories_center)
    rnn_trajectories_center = np.array(rnn_trajectories_center)
    print("shape of rnn_trajectories_center: ", rnn_trajectories_center.shape)

    # for i in range(8):
    #     # 随机从 grouped_trajectories 中选一组，打印出来
    #     random_group = grouped_trajectories[np.random.randint(0, len(grouped_trajectories))]
    #     print("random_group {}: ".format(i), random_group)
    #     for j in random_group:
    #         traj = final_traj_list_qc_pass[j]
    #         print(traj)

    qc_pass_goals = GE.batched_goals[jnp.array(qc_pass)].copy()
    # qc_pass_goals = GE.init_batched_states[jnp.array(qc_pass)].copy()
    # qc_pass_goals = GE.batched_goals.copy()
    print("shape of qc_pass_goals: ", qc_pass_goals.shape)

    print("qc ratio: ", n_qc_pass / goal_record.shape[0])

    ts_centered_env = []
    for i in range(len(qc_pass)):
        progress_bar(i, len(qc_pass))
        ts_centered_env.append(qc_pass[i])

    # 将 ts_centered_env 按照 trial_len_vars 从小到大排序
    trial_len_vars = np.array(trial_len_vars)
    ts_centered_env = np.array(ts_centered_env)
    sorted_idx = np.argsort(trial_len_vars)
    ts_centered_env = ts_centered_env[sorted_idx]
    trial_len_vars = trial_len_vars[sorted_idx]

    # with open("./logs/rf_pass_task_server.txt", "w") as f:
    #     for i, qc in enumerate(ts_centered_env):
    #         file_name = f"task_{qc}.json"
    #         trial_len_var = trial_len_vars[i]
    #         f.write(file_name + "\n")

    # 在 ridge_images 中加入平均噪声，分布在 [0.1, 0.2] 区间
    noise = np.random.uniform(-0.001, 0.001, size=ridge_images.shape)
    ridge_images = ridge_images + noise
    # 在 rnn_limit_rings_of_best_estimation_center_mat 中加入平均噪声，分布在 [-0.1, 0.1] 区间
    noise = np.random.uniform(-0.001, 0.001, size=rnn_trajectories_center.shape)
    rnn_trajectories_center = rnn_trajectories_center + noise

    train_view_1 = rnn_trajectories_center
    train_view_2 = ridge_images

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

    print("sum of scores: ", np.sum(scores))

    # 绘制 scores 的棒棒糖图
    plot_lollipop(scores, title="Canonical Correlation Analysis (CCA) of Ridge Representation and Policy Ring Manifolds "+' ('+args.nn_type+')', xlabel="Canonical mode", ylabel="Correlation", figsize=(12, 6))

    scores2= np.array([0.98828016, 0.98760128, 0.96405582, 0.4353967, 0.43087137, 0.42626436, 0.42440378, 0.42214389, 0.42173671, 0.41393636])
    
    plot_double_lollipop(scores, scores2,
                         label1="CCA by GRU in actual tasks", 
                         label2="CCA by action constraints", 
                         title="Comparison of Task-CCA and Constraint-CCA "+' ('+args.nn_type+')', 
                         xlabel="CCs", 
                         ylabel="Score", 
                         figsize=(12, 6), 
                         y_lim=(0, max(np.max(scores), np.max(scores2))*1.1))
    

if __name__ == "__main__":
    main()
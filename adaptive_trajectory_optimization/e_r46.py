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

    rnn_limit_rings_of_best_estimation_centers = []
    rnn_limit_rings_of_best_estimation_centers_0 = []
    ring_lengths = []
    diverse_set_trajectoies = []
    for i in range(len(configs)):
        _rnn_limit_rings_of_best_estimation_centers, dts = load_data_and_compute(configs[i][0], configs[i][1], configs[i][2], configs[i][3])
        rnn_limit_rings_of_best_estimation_centers.append(_rnn_limit_rings_of_best_estimation_centers)
        if i == 2:
            rnn_limit_rings_of_best_estimation_centers_0 = _rnn_limit_rings_of_best_estimation_centers.copy()
        diverse_set_trajectoies.append(dts)
        ring_length = configs[i][1]
        data_cap = _rnn_limit_rings_of_best_estimation_centers.shape[0]
        ring_length_ = np.array([ring_length for i in range(data_cap)])
        ring_lengths.append(ring_length_)

    ring_lengths = np.array(ring_lengths)
    ring_lengths = ring_lengths.reshape(ring_lengths.shape[0]*ring_lengths.shape[1])
    print(ring_lengths)

    diverse_set_trajectoies_mat = []
    for i in range(len(diverse_set_trajectoies)):
        length_aligned_trj = preprocess(diverse_set_trajectoies[i], 15)
        diverse_set_trajectoies_mat.append(length_aligned_trj)
        # print("diverse_set_trajectoies_mat[i].shape: ", diverse_set_trajectoies_mat[i].shape)
    diverse_set_trajectoies_mat = np.concatenate(diverse_set_trajectoies_mat, axis=0)
    print("diverse_set_trajectoies_mat.shape: ", diverse_set_trajectoies_mat.shape)


    # 将 rnn_limit_rings_of_best_estimation_centers 所有元素拼接起来
    rnn_limit_rings_of_best_estimation_center_mat = np.concatenate(rnn_limit_rings_of_best_estimation_centers, axis=0)
    print("rnn_limit_rings_of_best_estimation_center_mat.shape: ", rnn_limit_rings_of_best_estimation_center_mat.shape)

    # 对 rnn_limit_rings_of_best_estimation_center_mat 进行 PCA
    pca = PCA()
    pca.fit(rnn_limit_rings_of_best_estimation_center_mat)
    rnn_limit_rings_of_best_estimation_center_mat_pca = pca.transform(rnn_limit_rings_of_best_estimation_center_mat)
    print("rnn_limit_rings_of_best_estimation_center_mat_pca.shape: ", rnn_limit_rings_of_best_estimation_center_mat_pca.shape)

    grouped_rnn_limit_rings_of_best_estimation_center_mat_pca = []

    for i in range(len(configs)):
        grouped_rnn_limit_rings_of_best_estimation_center_mat_pca.append(rnn_limit_rings_of_best_estimation_center_mat_pca[i*configs[i][3]:(i+1)*configs[i][3]])

    # 计算角度映射
    rnn_limit_rings_of_best_estimation_center_mat_pca_2d = rnn_limit_rings_of_best_estimation_center_mat_pca[:, :2]
    # 计算 rnn_limit_rings_of_best_estimation_center_mat_pca_3d 中每个点相对于中心点的角度
    rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles = []
    for i in range(rnn_limit_rings_of_best_estimation_center_mat_pca_2d.shape[0]):
        rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles.append(np.arctan2(rnn_limit_rings_of_best_estimation_center_mat_pca_2d[i,1], rnn_limit_rings_of_best_estimation_center_mat_pca_2d[i,0]))
    rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles = np.array(rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles)
    # 将 rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles 转换到 [0, 2pi] 区间
    rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles = rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles - rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles.min()

    centers_all = [[] for i in range(15)]

    # 按照 ring_lengths 给 rnn_limit_rings_of_best_estimation_center_mat_pca 分配颜色值
    # 先创建一个长度为15的颜色列表
    colors = []
    # 指定随机种子为100
    np.random.seed(100)
    for i in range(15):
        colors.append(np.random.rand(3))
    
    sectors = 16
    for random_angle in range(0,360):

        progress_bar(random_angle, 360)

        random_angle *= (np.pi / 180)
        sector_angle = np.pi / sectors
        # 选中所有角度在 [random_angle - sector_angle, random_angle + sector_angle] 之间的点
        idx = np.where((rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles >= random_angle - sector_angle) & (rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles <= random_angle + sector_angle))
        rnn_limit_rings_of_best_estimation_center_mat_selected = rnn_limit_rings_of_best_estimation_center_mat_pca[idx]
        seq_len_selected = ring_lengths[idx]

        # 计算 rnn_limit_rings_of_best_estimation_center_mat_selected 中具有相同的 seq_len_selected 的中心点
        rnn_limit_rings_of_best_estimation_center_mat_selected_centers = []
        for i in range(1, 16):
            idx = np.where(seq_len_selected == i)
            rnn_limit_rings_of_best_estimation_center_mat_selected_centers.append(np.mean(rnn_limit_rings_of_best_estimation_center_mat_selected[idx], axis=0))
            
        rnn_limit_rings_of_best_estimation_center_mat_selected_centers = np.array(rnn_limit_rings_of_best_estimation_center_mat_selected_centers)

        vdim0 = 0
        vdim1 = 1
        vdim2 = 2

        for i in range(rnn_limit_rings_of_best_estimation_center_mat_selected_centers.shape[0]):
            point_3d = np.array(
                [
                    rnn_limit_rings_of_best_estimation_center_mat_selected_centers[i,vdim0], 
                    rnn_limit_rings_of_best_estimation_center_mat_selected_centers[i,vdim1], 
                    rnn_limit_rings_of_best_estimation_center_mat_selected_centers[i,vdim2]
                ]
            )
            centers_all[i].append(point_3d)

    centers_all = np.array(centers_all)
    print("centers_all.shape: ", centers_all.shape)

    return copy.deepcopy(centers_all), copy.deepcopy(configs), copy.deepcopy(rnn_limit_rings_of_best_estimation_center_mat), copy.deepcopy(grouped_rnn_limit_rings_of_best_estimation_center_mat_pca), pca, copy.deepcopy(diverse_set_trajectoies_mat)

if __name__ == "__main__":

    centers_all, configs, rnn_limit_rings_of_best_estimation_center_mat, grouped_rnn_limit_rings_of_best_estimation_center_mat_pca, neuron_pca, diverse_set_trajectoies_mat = compute_policyring_manifold()

    for g in grouped_rnn_limit_rings_of_best_estimation_center_mat_pca:
        print(g.shape)

    print("variance_ratio: ", neuron_pca.explained_variance_ratio_)

    pc_components = neuron_pca.components_
    print("pc_components.shape: ", pc_components.shape)

    print("shape of diverse_set_trajectoies_mat: ", diverse_set_trajectoies_mat.shape)
    print("shape of rnn_limit_rings_of_best_estimation_center_mat: ", rnn_limit_rings_of_best_estimation_center_mat.shape)


    pc_id = 0

    _pc = pc_components[pc_id]
    _pc_idx_sorted = np.argsort(_pc)
    _pc_idx_sorted_abs = np.argsort(np.abs(_pc))
    positive_max_neuron = _pc_idx_sorted[-1]
    negative_max_neuron = _pc_idx_sorted[0]
    abs_max_neuron = _pc_idx_sorted_abs[-1]

    print("positive_max_neuron: ", positive_max_neuron)
    print("negative_max_neuron: ", negative_max_neuron)
    print("abs_max_neuron: ", abs_max_neuron)

    # # 将 _pc 绘制成柱状图
    # fig, ax = plt.subplots()
    # ax.bar(np.arange(_pc.shape[0]), _pc)
    # ax.set_title("pc_id: " + str(pc_id))
    # plt.show()

    # 提取所有 diverse_set_trajectoies_mat 中末端位置相对于起点位置的向量
    trj_terminal_states = diverse_set_trajectoies_mat[:,-1] - diverse_set_trajectoies_mat[:,0] + np.array([10,10])
    
    print("trj_terminal_states.shape: ", trj_terminal_states.shape)
    
    print(trj_terminal_states)

    # 建立一个 21x21 的网格用于投票
    votes = np.zeros((21,21))
    votes_n = np.zeros((21,21))

    for i in range(trj_terminal_states.shape[0]):
        votes[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] += rnn_limit_rings_of_best_estimation_center_mat[i, positive_max_neuron]
        votes_n[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] += 1
        # votes[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] -= rnn_limit_rings_of_best_estimation_center_mat[i, negative_max_neuron]
        # votes[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] += np.abs(rnn_limit_rings_of_best_estimation_center_mat[i, abs_max_neuron])

    # 将 votes 的每个元素除以 votes_n 的对应元素
    votes = np.divide(votes, votes_n, out=np.zeros_like(votes), where=votes_n!=0)

    # 绘制投票结果
    fig = plt.figure()
    ax = fig.add_subplot(121)
    ax1 = fig.add_subplot(122)

    def button_clicked1(event):

        global pc_id

        if pc_id < 127:
            pc_id+=1

        _pc = pc_components[pc_id]
        _pc_idx_sorted = np.argsort(_pc)
        _pc_idx_sorted_abs = np.argsort(np.abs(_pc))
        positive_max_neuron = _pc_idx_sorted[-1]
        negative_max_neuron = _pc_idx_sorted[0]
        abs_max_neuron = _pc_idx_sorted_abs[-1]

        print("positive_max_neuron: ", positive_max_neuron)
        print("negative_max_neuron: ", negative_max_neuron)
        print("abs_max_neuron: ", abs_max_neuron)

        # 建立一个 21x21 的网格用于投票
        votes = np.zeros((21,21))
        votes_n = np.zeros((21,21))

        for i in range(trj_terminal_states.shape[0]):
            votes[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] += rnn_limit_rings_of_best_estimation_center_mat[i, positive_max_neuron]
            votes_n[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] += 1

            # votes[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] -= rnn_limit_rings_of_best_estimation_center_mat[i, negative_max_neuron]
            # votes[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] += np.abs(rnn_limit_rings_of_best_estimation_center_mat[i, abs_max_neuron])

        # 将 votes 的每个元素除以 votes_n 的对应元素
        votes = np.divide(votes, votes_n, out=np.zeros_like(votes), where=votes_n!=0)

        ax.clear()
        ax1.clear()

        ax.imshow(votes, cmap="viridis")
        ax1.bar(np.arange(_pc.shape[0]), _pc)
        # 在 ax1 中将 positive_max_neuron 标注为红色
        ax1.bar(positive_max_neuron, _pc[positive_max_neuron], color="red")
        # cbar = plt.colorbar(ax.imshow(votes, cmap="viridis"))
        # cbar.set_label("Votes")
        # 在画面正下方标注 pc_id
        ax1.set_title("pc_id: " + str(pc_id))
        ax.set_title("spatial firing of positive_max_neuron: " + str(positive_max_neuron))
        # 标注 ax 的 x/y 轴
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        plt.draw()

    def button_clicked2(event):

        global pc_id

        if pc_id > 0:
            pc_id-=1

        _pc = pc_components[pc_id]
        _pc_idx_sorted = np.argsort(_pc)
        _pc_idx_sorted_abs = np.argsort(np.abs(_pc))
        positive_max_neuron = _pc_idx_sorted[-1]
        negative_max_neuron = _pc_idx_sorted[0]
        abs_max_neuron = _pc_idx_sorted_abs[-1]

        print("positive_max_neuron: ", positive_max_neuron)
        print("negative_max_neuron: ", negative_max_neuron)
        print("abs_max_neuron: ", abs_max_neuron)

        # 建立一个 21x21 的网格用于投票
        votes = np.zeros((21,21))
        votes_n = np.zeros((21,21))

        for i in range(trj_terminal_states.shape[0]):
            votes[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] += rnn_limit_rings_of_best_estimation_center_mat[i, positive_max_neuron]
            votes_n[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] += 1
            # votes[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] -= rnn_limit_rings_of_best_estimation_center_mat[i, negative_max_neuron]
            # votes[int(trj_terminal_states[i,0]), int(trj_terminal_states[i,1])] += np.abs(rnn_limit_rings_of_best_estimation_center_mat[i, abs_max_neuron])

        # 将 votes 的每个元素除以 votes_n 的对应元素
        votes = np.divide(votes, votes_n, out=np.zeros_like(votes), where=votes_n!=0)

        ax.clear()
        ax1.clear()

        ax.imshow(votes, cmap="viridis")
        ax1.bar(np.arange(_pc.shape[0]), _pc)
        # 在 ax1 中将 positive_max_neuron 标注为红色
        ax1.bar(positive_max_neuron, _pc[positive_max_neuron], color="red")
        # 在画面正下方标注 pc_id
        ax1.set_title("pc_id: " + str(pc_id))
        ax.set_title("spatial firing of positive_max_neuron: " + str(positive_max_neuron))
        # 标注 ax 的 x/y 轴
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        plt.draw()

    button_ax1 = fig.add_axes([0.2, 0.02, 0.1, 0.05])
    button_ax2 = fig.add_axes([0.1, 0.02, 0.1, 0.05])
    # 创建按钮对象，并设置按钮的文本和位置
    button1 = Button(button_ax1, 'dim_forward')
    button2 = Button(button_ax2, 'dim_backward')
    # 绑定按钮的点击事件和响应函数
    button1.on_clicked(button_clicked1)
    button2.on_clicked(button_clicked2)

    ax.imshow(votes, cmap="viridis")
    ax1.bar(np.arange(_pc.shape[0]), _pc)
    # 在 ax1 中将 positive_max_neuron 标注为红色
    ax1.bar(positive_max_neuron, _pc[positive_max_neuron], color="red")

    # 在画面正下方标注 pc_id
    ax1.set_title("pc_id: " + str(pc_id))
    ax.set_title("spatial firing of positive_max_neuron: " + str(positive_max_neuron))

    # 标注 ax 的 x/y 轴
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    plt.show()

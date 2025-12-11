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

from matplotlib import cm
from matplotlib.colors import Normalize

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

    # 计算角度映射
    rnn_limit_rings_of_best_estimation_center_mat_pca_2d = rnn_limit_rings_of_best_estimation_center_mat_pca[:, :2]
    # 计算 rnn_limit_rings_of_best_estimation_center_mat_pca_3d 中每个点相对于中心点的角度
    rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles = []
    for i in range(rnn_limit_rings_of_best_estimation_center_mat_pca_2d.shape[0]):
        rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles.append(np.arctan2(rnn_limit_rings_of_best_estimation_center_mat_pca_2d[i,1], rnn_limit_rings_of_best_estimation_center_mat_pca_2d[i,0]))
    rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles = np.array(rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles)
    # 将 rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles 转换到 [0, 2pi] 区间
    rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles = rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles - rnn_limit_rings_of_best_estimation_center_mat_pca_3d_angles.min()

    # rnn_limit_rings_of_best_estimation_center_mat_pca = pca0.transform(rnn_limit_rings_of_best_estimation_center_mat)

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

        # # 给 rnn_limit_rings_of_best_estimation_center_mat_pca 中的每个点分配颜色
        # rnn_limit_rings_of_best_estimation_center_mat_pca_colors = []
        # for i in range(rnn_limit_rings_of_best_estimation_center_mat_selected.shape[0]):
        #     rnn_limit_rings_of_best_estimation_center_mat_pca_colors.append(colors[seq_len_selected[i]-1])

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

    return copy.deepcopy(centers_all), copy.deepcopy(configs), copy.deepcopy(rnn_limit_rings_of_best_estimation_center_mat), pca

if __name__ == "__main__":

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

    """ load model
    """
    params = load_weights(rpl_config.model_pth)

    """ create agent
    """
    if rpl_config.nn_type == "vanilla":
        model = RNN(hidden_dims = rpl_config.nn_size)
    elif rpl_config.nn_type == "gru":
        model = GRU(hidden_dims = rpl_config.nn_size)

    centers_all, configs1, rnn_limit_rings_of_best_estimation_center_mat, pca = compute_policyring_manifold()

    print("shape of centers_all: ", centers_all.shape)
    print("shape of rnn_limit_rings_of_best_estimation_center_mat: ", rnn_limit_rings_of_best_estimation_center_mat.shape)


    # 生成一个二进制串集合，其中每个元素都是一个长度为8的二进制串，要求这些二进制串从 000000000 遍历到 111111111
    binary_set = set()
    for i in range(256):
        binary_string = format(i, '08b')
        binary_set.add(binary_string)
    # 将 binary_set 中的 11111111 元素删除
    binary_set.remove("11111111")
    # 将 binary_set 中所有格式为 "x1x1x1x1" 的元素删除
    binary_set_bk = binary_set.copy()
    for binary in binary_set_bk:
        if binary[1] == '1' and binary[3] == '1' and binary[4] == '1' and binary[6] == '1':
            binary_set.remove(binary)
    print("binary_set: ", binary_set)
    
    # 对 binary_set 进行排序，使得其中的元素从 00000000 遍历到 11111110
    binary_list = sorted(binary_set)
    # 将 binary_list 中的每个元素进行这样的操作：在中间插入一个0，例如 "00000000" 转换为 "000000000"；然后在结尾处插入一个0，例如 "000000000" 转换为 "0000000000"
    binary_list = [i[:4] + "0" + i[4:] + "0" for i in binary_list]
    # 将 binary_list 中的元素转换为整数数组，例如 "00000000" 转换为 [0, 0, 0, 0, 0, 0, 0, 0]
    binary_list = [list(map(int, list(i))) for i in binary_list]
    binary_list = np.array(binary_list)
    print("shape of binary_list: ", binary_list.shape)

    for b in range(binary_list.shape[0]):

        # obs_test = np.array([1,1,1,0,0,1,0,0,1,0])
        # obs_test = np.array([1,0,0,1,0,0,1,1,1,0])
        # obs_test = np.array([1,1,1,1,0,0,1,0,0,0])
        # obs_test = np.array([0,0,1,0,0,1,1,1,1,0])

        obs_test = binary_list[b]
        obs_zero = np.zeros(10)

        interaction_field = []

        # 计算 Interaction Field
        for i in range(rnn_limit_rings_of_best_estimation_center_mat.shape[0]):

            progress_bar(i, rnn_limit_rings_of_best_estimation_center_mat.shape[0])

            hidden_state = rnn_limit_rings_of_best_estimation_center_mat[i]
            new_state, _ = model_forward(params, hidden_state, obs_zero, model)
            interacted_state, _ = model_forward(params, hidden_state, obs_test, model)
            interaction_vector = interacted_state - new_state
            interaction_field.append(interaction_vector)

        interaction_field = np.array(interaction_field)

        print("shape of interaction_field: ", interaction_field.shape)

        rnn_limit_rings_of_best_estimation_center_mat_pca = pca.transform(rnn_limit_rings_of_best_estimation_center_mat)

        interaction_field_pca = pca.transform(interaction_field + pca.mean_)

        # # 計算 interaction_field 的 pca
        # pca_interaction_field = PCA()
        # pca_interaction_field.fit(interaction_field)
        # # 繪製 pca_interaction_field 的 explained_variance_ratio_
        # plt.plot(np.cumsum(pca_interaction_field.explained_variance_ratio_))
        # plt.xlabel('number of components')
        # plt.ylabel('cumulative explained variance')
        # plt.show()

        # 按照 ring_lengths 给 rnn_limit_rings_of_best_estimation_center_mat_pca 分配颜色值
        # 先创建一个长度为15的颜色列表
        colors = []
        # 指定随机种子为100
        np.random.seed(100)
        for i in range(15):
            colors.append(np.random.rand(3))

        # 将 ridge_images_pca_grouped 绘制到3D视图中
        fig = plt.figure()
        ax1 = fig.add_subplot(111, projection='3d')

        # # 可视化 rnn_limit_rings_of_best_estimation_center_mat_pca
        # ax1.scatter(rnn_limit_rings_of_best_estimation_center_mat_pca[:,0], 
        #             rnn_limit_rings_of_best_estimation_center_mat_pca[:,1], 
        #             rnn_limit_rings_of_best_estimation_center_mat_pca[:,2], c='blue', s=5, alpha=0.1)
        
        # # 可视化 interaction_field_pca
        # ax1.quiver(rnn_limit_rings_of_best_estimation_center_mat_pca[:,0],
        #             rnn_limit_rings_of_best_estimation_center_mat_pca[:,1],
        #             rnn_limit_rings_of_best_estimation_center_mat_pca[:,2],
        #             interaction_field_pca[:,0],
        #             interaction_field_pca[:,1],
        #             interaction_field_pca[:,2], color='red', length=0.5, arrow_length_ratio=0.3)

        # # 可视化 interaction_field_pca
        # norm = Normalize(vmin=min(interaction_field_pca[:,2]), vmax=max(interaction_field_pca[:,2]))
        # cmap = cm.get_cmap('RdYlBu')
        # ax1.quiver(rnn_limit_rings_of_best_estimation_center_mat_pca[:,0],
        #         rnn_limit_rings_of_best_estimation_center_mat_pca[:,1],
        #         rnn_limit_rings_of_best_estimation_center_mat_pca[:,2],
        #         interaction_field_pca[:,0],
        #         interaction_field_pca[:,1],
        #         interaction_field_pca[:,2], color=cmap(norm(interaction_field_pca[:,2])), length=0.5, arrow_length_ratio=0.3)
        
        # 计算 arrow_lengths
        arrow_lengths = np.linalg.norm(interaction_field, axis=1)

        """ 计算交互向量与方向角的夹角
        """
        rnn_limit_rings_of_best_estimation_center_mat_mean = np.mean(rnn_limit_rings_of_best_estimation_center_mat, axis=0)
        # 计算 rnn_limit_rings_of_best_estimation_center_mat 中的每个点相对于中心点的向量
        rnn_limit_rings_of_best_estimation_center_mat_vectors = rnn_limit_rings_of_best_estimation_center_mat - rnn_limit_rings_of_best_estimation_center_mat_mean
        # 计算 interaction_field 中的每个元素与 rnn_limit_rings_of_best_estimation_center_mat_vectors 中的每个元素的夹角
        angles = []
        for i in range(interaction_field.shape[0]):
            angle = np.arccos(np.dot(interaction_field[i], rnn_limit_rings_of_best_estimation_center_mat_vectors[i])/(np.linalg.norm(interaction_field[i])*np.linalg.norm(rnn_limit_rings_of_best_estimation_center_mat_vectors[i])))
            angles.append(angle)
        angles = np.array(angles)
        # 将 angles 转换到 [0, 1] 区间
        angles = angles - angles.min()
        angles = angles / angles.max()
        # print("range of angles: ", angles.min(), angles.max())

        # 可视化 interaction_field_pca
        cmap = cm.get_cmap('RdYlBu')
        cmap = cmap.reversed()
        vmin = min(arrow_lengths)
        vmax = max(arrow_lengths)
        arrow_lengths = (arrow_lengths - vmin) / (vmax - vmin)

        mixed_ = arrow_lengths + angles
        mixed_ = mixed_ - mixed_.min()
        mixed_ = mixed_ / mixed_.max()

        # ax1.quiver(rnn_limit_rings_of_best_estimation_center_mat_pca[:,0],
        #         rnn_limit_rings_of_best_estimation_center_mat_pca[:,1],
        #         rnn_limit_rings_of_best_estimation_center_mat_pca[:,2],
        #         interaction_field_pca[:,0],
        #         interaction_field_pca[:,1],
        #         interaction_field_pca[:,2], color=cmap(norms), length=0.5, arrow_length_ratio=0.3)
        
        for i in range(interaction_field_pca.shape[0]):
            ax1.quiver(rnn_limit_rings_of_best_estimation_center_mat_pca[i,0],
                    rnn_limit_rings_of_best_estimation_center_mat_pca[i,1],
                    rnn_limit_rings_of_best_estimation_center_mat_pca[i,2],
                    interaction_field_pca[i,0],
                    interaction_field_pca[i,1],
                    interaction_field_pca[i,2], 
                    # color=cmap(arrow_lengths[i]), 
                    # color=cmap(angles[i]), 
                    color=cmap(mixed_[i]), 
                    length=0.5, arrow_length_ratio=0.7)

        # 绘制颜色条
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
        # sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
        sm.set_array([])
        plt.colorbar(sm)

        # 设置为自顶向下俯视
        ax1.view_init(elev=90, azim=0)
        plt.show()

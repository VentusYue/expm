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
from scipy.spatial import KDTree
from sklearn.linear_model import LinearRegression
import umap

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


def main():

    seq_len = 15
    redundancy = 5
    diverse_set_capacity = 5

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
            # print("shape of rnn_limit_rings_of_best_estimation[i] is: ", rnn_limit_rings_of_best_estimation[i].shape)
        rnn_limit_rings_of_best_estimation_center = np.array(rnn_limit_rings_of_best_estimation_center)
        print("rnn_limit_rings_of_best_estimation_center.shape: ", rnn_limit_rings_of_best_estimation_center.shape)

        # load obs data
        file_name = "obs_data_" + nn_type + "_" + str(seq_len) + "_" + str(redundancy) + "_" + str(diverse_set_capacity) + ".npz"
        obs_file = np.load("./logs/" + file_name)
        obs_data = obs_file["obs_data"]
        diverse_set_trajectoies = obs_file["diverse_set_trajectoies"]
        diverse_set_actions = obs_file["diverse_set_actions"]

        print("shape of obs_data is: ", obs_data.shape)

        return rnn_limit_rings_of_best_estimation_center, copy.deepcopy(rnn_limit_rings_of_best_estimation)
    
    configs = [

        [nn_type, 6, 1, 100],
        # [nn_type, 7, 1, 100],
        # [nn_type, 8, 1, 100],
        # [nn_type, 9, 1, 100],
        # [nn_type, 10, 1, 100],
        # [nn_type, 11, 1, 100],
        # [nn_type, 12, 1, 100],
        # [nn_type, 13, 1, 100],
        # [nn_type, 14, 1, 100],
        # [nn_type, 15, 1, 100],
        
        ]

    rnn_limit_rings_of_best_estimation_centers = []
    policy_rings_raw_data = []
    for i in range(len(configs)):
        centers, raw_data = load_data_and_compute(configs[i][0], configs[i][1], configs[i][2], configs[i][3])
        rnn_limit_rings_of_best_estimation_centers.append(centers)
        policy_rings_raw_data.append(raw_data)

    # 将 rnn_limit_rings_of_best_estimation_centers 所有元素拼接起来
    rnn_limit_rings_of_best_estimation_center_mat = np.concatenate(rnn_limit_rings_of_best_estimation_centers, axis=0)

    # 对 rnn_limit_rings_of_best_estimation_center_mat 进行 PCA
    pca = PCA()
    pca.fit(rnn_limit_rings_of_best_estimation_center_mat)

    # 使用 PCA 对 rnn_limit_rings_of_best_estimation_centers 中的所有数据，逐个进行降维
    rnn_limit_rings_of_best_estimation_centers_pca = []
    for i in range(len(rnn_limit_rings_of_best_estimation_centers)):
        rnn_limit_rings_of_best_estimation_centers_pca.append(pca.transform(rnn_limit_rings_of_best_estimation_centers[i]))

    def get_proximal_points(estimation_centers, rnd_idx):
        """Finds the k nearest neighbors of a point on a high-dimensional ring.

        Args:
            estimation_centers: A (100, 128) numpy array of points on the ring.
            rnd_idx: A random index into the estimation_centers array.

        Returns:
            A (10, 128) numpy array representing the 10 nearest neighbors.
        """

        # Build a KDTree for efficient nearest neighbor search.
        tree = KDTree(estimation_centers)

        # Find the k nearest neighbors of the point with index rnd_idx.
        k = 15
        _, neighbors = tree.query(estimation_centers[rnd_idx], k=k)

        # Find the pair of neighbors that are farthest apart.
        max_distance = 0
        farthest_pair = None
        for i in range(k):
            for j in range(i + 1, k):
                distance = np.linalg.norm(estimation_centers[neighbors[i]] - estimation_centers[neighbors[j]])
                if distance > max_distance:
                    max_distance = distance
                    farthest_pair = (neighbors[i], neighbors[j])

        return estimation_centers[neighbors], farthest_pair


    def estimate_tangent_vector(estimation_centers, rnd_idx):
        """Estimates the tangent vector of a point on a high-dimensional ring.

        Args:
            estimation_centers: A (100, 128) numpy array of points on the ring.
            rnd_idx: A random index into the estimation_centers array.

        Returns:
            A (128,) numpy array representing the estimated tangent vector.
        """

        # Build a KDTree for efficient nearest neighbor search.
        tree = KDTree(estimation_centers)

        # Find the k nearest neighbors of the point with index rnd_idx.
        k = 10
        _, neighbors = tree.query(estimation_centers[rnd_idx], k=k)

        # Find the pair of neighbors that are farthest apart.
        max_distance = 0
        farthest_pair = None
        for i in range(k):
            for j in range(k):
                distance = np.linalg.norm(estimation_centers[neighbors[i]] - estimation_centers[neighbors[j]])
                if distance > max_distance:
                    max_distance = distance
                    farthest_pair = (neighbors[i], neighbors[j])

        # Estimate the tangent vector as the vector between the two farthest neighbors.
        tangent_vector = estimation_centers[farthest_pair[1]] - estimation_centers[farthest_pair[0]]
        
        # Normalize the tangent vector.
        tangent_vector =  tangent_vector/np.linalg.norm(tangent_vector)

        return tangent_vector
    
    tangent_vectors = []
    for i in range(len(rnn_limit_rings_of_best_estimation_centers)):
        _tangent_vectors = []
        for j in range(len(rnn_limit_rings_of_best_estimation_centers[i])):
            tv = estimate_tangent_vector(rnn_limit_rings_of_best_estimation_centers[i], j)
            _tangent_vectors.append(tv)
        tangent_vectors.append(_tangent_vectors)

    tangent_vectors = np.array(tangent_vectors)
    print("tangent_vectors.shape: ", tangent_vectors.shape)
    # print(tangent_vectors)

    # 计算 tangent_vector_quivers
    tangent_vector_quivers = []
    for i in range(len(rnn_limit_rings_of_best_estimation_centers)):
        _tangent_vector_quivers = []
        for j in range(len(rnn_limit_rings_of_best_estimation_centers[i])):
            _tangent_vector_quivers.append(rnn_limit_rings_of_best_estimation_centers[i][j] + tangent_vectors[i,j])
        tangent_vector_quivers.append(_tangent_vector_quivers)

    # tangent_vector_quivers = np.array(tangent_vector_quivers)
    tangent_vector_quivers_pca = []
    for i in range(len(tangent_vector_quivers)):
        tangent_vector_quivers_pca.append(pca.transform(tangent_vector_quivers[i]))
    tangent_vector_quivers_pca = np.array(tangent_vector_quivers_pca)


    rnd_idx = random.randint(0, len(policy_rings_raw_data[0])-1)
    print("rnd_idx: ", rnd_idx)
    policy_choosen = policy_rings_raw_data[0][rnd_idx]
    print("policy_choosen.shape: ", policy_choosen.shape)

    # 计算 policy_choosen 的中心位置序列
    policy_choosen_centers = np.mean(policy_choosen, axis=(1))
    print("policy_choosen_centers.shape: ", policy_choosen_centers.shape)
    policy_choosen_centers_pca = pca.transform(policy_choosen_centers)


    # 载入神经轨迹文件
    file_name = "./logs/rnn_trajectories_qc_pass_" + rpl_config.nn_type + "_" + str(rpl_config.nn_size) + ".npz"
    rnn_trajectories_file = np.load(file_name)
    rnn_trajectories_qc_pass = rnn_trajectories_file["rnn_trajectories_qc_pass"]
    print("rnn_trajectories_qc_pass.shape: ", rnn_trajectories_qc_pass.shape)

    rnn_trajectories_rings = rnn_trajectories_qc_pass[:,-20:-1,:]
    print("rnn_trajectories_rings.shape: ", rnn_trajectories_rings.shape)

    rnn_trajectories_rings_pca = []
    for i in range(rnn_trajectories_rings.shape[0]):
        progress_bar(i, rnn_trajectories_rings.shape[0])
        rnn_trajectories_rings_pca.append(pca.transform(rnn_trajectories_rings[i]))

    policy_rings_raw_data_pca = []
    policy_rings_raw_data_flat_contat = []
    for j in range(len(policy_rings_raw_data[0])):
        policy_rings_raw_data_flat = policy_rings_raw_data[0][j].reshape(-1, policy_rings_raw_data[0][j].shape[-1])
        policy_rings_raw_data_pca.append(pca.transform(policy_rings_raw_data_flat))
        policy_rings_raw_data_flat_contat.append(policy_rings_raw_data_flat)

    policy_rings_raw_data_flat_contat = np.concatenate(policy_rings_raw_data_flat_contat, axis=0)
    print("policy_rings_raw_data_flat_contat.shape: ", policy_rings_raw_data_flat_contat.shape)

    # 将 policy_rings_raw_data_pca 展开成二维数组
    policy_rings_raw_data_pca_arr = policy_rings_raw_data_pca[0]
    for i in range(1, len(policy_rings_raw_data_pca)):
        policy_rings_raw_data_pca_arr = np.concatenate((policy_rings_raw_data_pca_arr, policy_rings_raw_data_pca[i]), axis=0)


    # 使用不同的颜色将 rnn_limit_rings_of_best_estimation_centers_pca 中的所有数据进行可视化
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    for i in range(len(rnn_limit_rings_of_best_estimation_centers_pca)):
        ax.scatter(rnn_limit_rings_of_best_estimation_centers_pca[i][:,0], rnn_limit_rings_of_best_estimation_centers_pca[i][:,1], rnn_limit_rings_of_best_estimation_centers_pca[i][:,2], s=5)
        print("rnn_limit_rings_of_best_estimation_centers_pca[i].shape: ", rnn_limit_rings_of_best_estimation_centers_pca[i].shape)

    # 将 policy_rings_raw_data_pca_arr 进行可视化
    ax.scatter(policy_rings_raw_data_pca_arr[:,0], policy_rings_raw_data_pca_arr[:,1], policy_rings_raw_data_pca_arr[:,2], c='r', s=5)

    # # 将 tangent_vector_quivers_pca 进行可视化
    # for i in range(tangent_vector_quivers_pca.shape[0]):
    #     for j in range(tangent_vector_quivers_pca.shape[1]):
    #         ax.quiver(rnn_limit_rings_of_best_estimation_centers_pca[i][j,0], rnn_limit_rings_of_best_estimation_centers_pca[i][j,1], rnn_limit_rings_of_best_estimation_centers_pca[i][j,2], 
    #                   rnn_limit_rings_of_best_estimation_centers_pca[i][j,0] - tangent_vector_quivers_pca[i,j,0],
    #                     rnn_limit_rings_of_best_estimation_centers_pca[i][j,1] - tangent_vector_quivers_pca[i,j,1],
    #                     rnn_limit_rings_of_best_estimation_centers_pca[i][j,2] - tangent_vector_quivers_pca[i,j,2],
    #                     length=0.1, normalize=True, color='r'
    #                   )
    
    # # 将 policy_choosen_centers_pca 的中心点进行可视化
    # ax.scatter(np.mean(policy_choosen_centers_pca[:,0]), np.mean(policy_choosen_centers_pca[:,1]), np.mean(policy_choosen_centers_pca[:,2]), s=100, c='r')

    # 获取X轴的范围
    x_min, x_max = rnn_limit_rings_of_best_estimation_centers_pca[0][:,0].min(), rnn_limit_rings_of_best_estimation_centers_pca[0][:,0].max()
    x_min, x_max = x_min*1.5, x_max*1.5
    # 设置Y轴和Z轴的范围与X轴一致
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(x_min, x_max)
    ax.set_zlim(x_min, x_max)

    plt.show()

    # 将 policy_rings_raw_data_flat_contat 进行 PCA，然后只保留前6个主成分，然后把数据还原回原始空间中
    pca = PCA()
    pca.fit(policy_rings_raw_data_flat_contat)
    policy_rings_raw_data_flat_contat_pca = pca.transform(policy_rings_raw_data_flat_contat)
    policy_rings_raw_data_flat_contat_pca[:,3:] = 0
    policy_rings_raw_data_flat_contat_clean = pca.inverse_transform(policy_rings_raw_data_flat_contat_pca)

    # # 将 policy_rings_raw_data_flat_contat_pca 进行3D可视化
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # ax.scatter(policy_rings_raw_data_flat_contat_pca[:,0], policy_rings_raw_data_flat_contat_pca[:,1], policy_rings_raw_data_flat_contat_pca[:,2], c='r', s=5)
    # plt.show()

    # Perform UMAP dimensionality reduction
    reducer = umap.UMAP(n_components=3, n_neighbors=20, min_dist=0.1, init='spectral')
    embedding = reducer.fit_transform(policy_rings_raw_data_flat_contat_clean)

    print("embedding.shape: ", embedding.shape)

    # 对 embedding 进行随机采样，采样1000个点
    idx = np.random.choice(embedding.shape[0], 1000, replace=False)
    embedding = embedding[idx]

    # Visualize the embedding in 3D space
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2], c='b', s=1)
    plt.show()


if __name__ == "__main__":
    main()
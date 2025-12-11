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


    # 使用不同的颜色将 rnn_limit_rings_of_best_estimation_centers_pca 中的所有数据进行可视化
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    for i in range(len(rnn_limit_rings_of_best_estimation_centers_pca)):
        ax.scatter(rnn_limit_rings_of_best_estimation_centers_pca[i][:,0], rnn_limit_rings_of_best_estimation_centers_pca[i][:,1], rnn_limit_rings_of_best_estimation_centers_pca[i][:,2], s=5)
        print("rnn_limit_rings_of_best_estimation_centers_pca[i].shape: ", rnn_limit_rings_of_best_estimation_centers_pca[i].shape)

    # # 将 policy_choosen 进行可视化
    # for i in range(policy_choosen.shape[0]):
    #     policy_choosen_pca = pca.transform(policy_choosen[i])
    #     ax.plot(policy_choosen_pca[:,0], policy_choosen_pca[:,1], policy_choosen_pca[:,2], c='r', linewidth=0.5)

    # 将 tangent_vector_quivers_pca 进行可视化
    for i in range(tangent_vector_quivers_pca.shape[0]):
        for j in range(tangent_vector_quivers_pca.shape[1]):
            ax.quiver(rnn_limit_rings_of_best_estimation_centers_pca[i][j,0], rnn_limit_rings_of_best_estimation_centers_pca[i][j,1], rnn_limit_rings_of_best_estimation_centers_pca[i][j,2], 
                      rnn_limit_rings_of_best_estimation_centers_pca[i][j,0] - tangent_vector_quivers_pca[i,j,0],
                        rnn_limit_rings_of_best_estimation_centers_pca[i][j,1] - tangent_vector_quivers_pca[i,j,1],
                        rnn_limit_rings_of_best_estimation_centers_pca[i][j,2] - tangent_vector_quivers_pca[i,j,2],
                        length=0.2, normalize=True, color='r'
                      )
    
    # 将 policy_choosen_centers_pca 的中心点进行可视化
    ax.scatter(np.mean(policy_choosen_centers_pca[:,0]), np.mean(policy_choosen_centers_pca[:,1]), np.mean(policy_choosen_centers_pca[:,2]), s=100, c='r')

    # 获取X轴的范围
    x_min, x_max = rnn_limit_rings_of_best_estimation_centers_pca[0][:,0].min(), rnn_limit_rings_of_best_estimation_centers_pca[0][:,0].max()
    x_min, x_max = x_min*1.5, x_max*1.5
    # 设置Y轴和Z轴的范围与X轴一致
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(x_min, x_max)
    ax.set_zlim(x_min, x_max)

    plt.show()

    """ 统计满足要求的极限环，与 tangent_vector 之间的正交程度
    """

    # 1. 为PR上的每个点，筛选距离最近的极限环
    proximal_limit_rings = []
    for i in range(len(rnn_limit_rings_of_best_estimation_centers)):
        proximal_limit_ring = []
        for j in range(len(rnn_limit_rings_of_best_estimation_centers[i])):
            limit_ring = policy_rings_raw_data[i][j]
            # print("limit_ring.shape: ", limit_ring.shape)
            limit_ring_centers = np.mean(limit_ring, axis=(1))
            # print("limit_ring_centers.shape: ", limit_ring_centers.shape)
            center = rnn_limit_rings_of_best_estimation_centers[i][j]
            # print("center.shape: ", center.shape)
            # 计算 center 与 limit_ring_centers 中的每个点的距离，并筛选出距离最近的10个点
            dists = []
            k = 20
            for kk in range(limit_ring_centers.shape[0]):
                dists.append(np.linalg.norm(center - limit_ring_centers[kk]))
            dists = np.array(dists)
            idxs = np.argsort(dists)
            proximal_limit_ring.append(limit_ring[idxs[:k]])
        proximal_limit_ring = np.array(proximal_limit_ring)
        print("proximal_limit_ring.shape: ", proximal_limit_ring.shape)
        proximal_limit_rings.append(proximal_limit_ring)

    # 2. 计算每个极限环与其对应的PR上的点的 tangent_vector 之间的正交程度
    orthogonality = []
    for geo_id in range(proximal_limit_rings[0].shape[0]):
        for ring_id in range(proximal_limit_rings[0][geo_id].shape[0]):

            ring = proximal_limit_rings[0][geo_id][ring_id]
            # 用PCA进行ring的平面拟合
            # 将 ring 自复制10次，然后进行PCA
            pca = PCA()
            pca.fit(ring)
            # # 打印前两个主成分的方差比例
            # print("pca.explained_variance_ratio_: ", pca.explained_variance_ratio_[0:2])
            # 提取前两个主成分向量
            pc1 = pca.components_[0]
            pc2 = pca.components_[1]

            pc1_norm = pc1/np.linalg.norm(pc1)
            pc2_norm = pc2/np.linalg.norm(pc2)

            tangent_vector_norm = tangent_vectors[0][geo_id]/np.linalg.norm(tangent_vectors[0][geo_id])

            dot_products = []

            dot_products.append(np.dot(pc1_norm, tangent_vector_norm))
            dot_products.append(np.dot(pc2_norm, tangent_vector_norm))

            dot_products = np.array(dot_products)

            orthogonality.append(dot_products)
            
    orthogonality = np.array(orthogonality)
    print("orthogonality.shape: ", orthogonality.shape)

    # 将 orthogonality reshape成一维数组
    orthogonality = orthogonality.reshape(-1)

    # 制造两组随机128维向量，每组100个，每个维度分布在[-1,1]之间
    n_ = int(np.sqrt(orthogonality.shape[0]))
    random_vectors_A, random_vectors_B = np.random.uniform(-1, 1, size=(n_, 128)), np.random.uniform(-1, 1, size=(n_, 128))
    # 计算两组随机向量之间的点积
    orthogonality_rnd = []
    for i in range(random_vectors_A.shape[0]):
        for j in range(random_vectors_B.shape[0]):
            v1_norm = random_vectors_A[i]/np.linalg.norm(random_vectors_A[i])
            v2_norm = random_vectors_B[j]/np.linalg.norm(random_vectors_B[j])
            orthogonality_rnd.append(np.dot(v1_norm, v2_norm))
    orthogonality_rnd = np.array(orthogonality_rnd)
    orthogonality_rnd = orthogonality_rnd.reshape(-1)

    # 统计 orthogonality 和 orthogonality_rnd 的直方图分布
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.hist(orthogonality, bins=100, label="orthogonality")
    ax.hist(orthogonality_rnd, bins=100, label="orthogonality_rnd")
    ax.legend()
    plt.show()



if __name__ == "__main__":
    main()
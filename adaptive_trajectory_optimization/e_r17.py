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

        return rnn_limit_rings_of_best_estimation_center
    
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
    for i in range(len(configs)):
        rnn_limit_rings_of_best_estimation_centers.append(load_data_and_compute(configs[i][0], configs[i][1], configs[i][2], configs[i][3]))

    # 将 rnn_limit_rings_of_best_estimation_centers 所有元素拼接起来
    rnn_limit_rings_of_best_estimation_center_mat = np.concatenate(rnn_limit_rings_of_best_estimation_centers, axis=0)
    print("rnn_limit_rings_of_best_estimation_center_mat.shape: ", rnn_limit_rings_of_best_estimation_center_mat.shape)

    # 对 rnn_limit_rings_of_best_estimation_center_mat 进行 PCA
    pca = PCA()
    pca.fit(rnn_limit_rings_of_best_estimation_center_mat)

    # 使用 PCA 对 rnn_limit_rings_of_best_estimation_centers 中的所有数据，逐个进行降维
    rnn_limit_rings_of_best_estimation_centers_pca = []
    for i in range(len(rnn_limit_rings_of_best_estimation_centers)):
        rnn_limit_rings_of_best_estimation_centers_pca.append(pca.transform(rnn_limit_rings_of_best_estimation_centers[i]))

    # 使用不同的颜色将 rnn_limit_rings_of_best_estimation_centers_pca 中的所有数据进行可视化
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    for i in range(len(rnn_limit_rings_of_best_estimation_centers_pca)):
        ax.scatter(rnn_limit_rings_of_best_estimation_centers_pca[i][:,0], rnn_limit_rings_of_best_estimation_centers_pca[i][:,1], rnn_limit_rings_of_best_estimation_centers_pca[i][:,2], s=5)

    # 获取X轴的范围
    x_min, x_max = rnn_limit_rings_of_best_estimation_centers_pca[0][:,0].min(), rnn_limit_rings_of_best_estimation_centers_pca[0][:,0].max()
    x_min, x_max = x_min*1.5, x_max*1.5
    # 设置Y轴和Z轴的范围与X轴一致
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(x_min, x_max)
    ax.set_zlim(x_min, x_max)

    plt.show()

    """ load task
    """
    landscapes, states, goals = [], [], []
    rf_task_file = "./data/rf_pass_task_"+nn_type+".txt"
    rf_task_list = []
    for line in open(rf_task_file):
        rf_task_list.append(line.strip())
    print("len of tf_task_list: ", len(rf_task_list))
    # print("tf_task_list: ", tf_task_list)
    # dir_path = "./data/adaptive_trajectory_optimization/task_envs/"
    dir_path = "./data/adaptive_trajectory_optimization/task_envs_rnd/"
    for tt in rf_task_list:
        # get complete path
        task_pth = dir_path + str(tt)
        landscape, state, goal = load_task(task_pth, display=False)

        landscapes.append(landscape)
        states.append(state)
        goals.append(goal)

    num_envs = len(landscapes)

    states = jnp.array(states)
    goals = jnp.array(goals)

    print("shape of states: ", states.shape)
    print("shape of goals: ", goals.shape)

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

    """ create grid env
    """
    start_time = time.time()
    GE = GridEnv(landscapes = landscapes, width = 12, height = 12, num_envs_per_landscape = 1, reward_free=True)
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
    
    trajectories = []
    goal_record = []
    obs_record = []
    neural_states = []
    action_record = []

    rnn_state = model.initial_state(GE.num_envs)

    rkey = jax.random.PRNGKey(np.random.randint(0, 1000000))

    rnd_inx = jax.random.randint(rkey, (1,), 0, num_envs)

    for t in range(rpl_config.life_duration):

        progress_bar(t, rpl_config.life_duration)

        """ model forward and step the env
        """
        rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
        batched_actions = get_action_vmap(y1)
        batched_goal_reached, concat_obs = GE.step(batched_actions, reset=True)

        trajectories.append(np.array(GE.batched_states))
        obs_record.append(np.array(concat_obs))
        action_record.append(np.array(batched_actions))
        neural_states.append(np.array(rnn_state))
        goal_record.append(batched_goal_reached)

        # img = GE.render(rnd_inx[0])
        # cv2.imshow("img", img)
        # if(cv2.waitKey(1) == ord('q')):
        #     break

    trajectories = np.array(trajectories)
    obs_record = np.array(obs_record)
    action_record = np.array(action_record)
    neural_states = np.array(neural_states)

    trajectories = np.swapaxes(trajectories, 0, 1)
    obs_record = np.swapaxes(obs_record, 0, 1)
    action_record = np.swapaxes(action_record, 0, 1)
    neural_states = np.swapaxes(neural_states, 0, 1)

    goal_record = np.array(goal_record).T

    print("shape of trajectories: ", trajectories.shape)
    print("shape of obs_record: ", obs_record.shape)
    print("shape of action_record: ", action_record.shape)
    print("shape of neural_states: ", neural_states.shape)
    print("shape of goal_record: ", goal_record.shape)

    """ 分割最终的循环路径
    """
    # 定义最终轨迹为：一条轨迹中最后一次 goal（包含） 到前一次 goal的下一步（包含）之间的轨迹
    # 将所有 qc_pass 的最终轨迹提取出来
    trajectories_final_qc_pass = []
    # 生成 goal_reached 的倒序版本
    goal_reached_reverse = goal_record[:, ::-1]
    trajectories_reverse = trajectories[:, ::-1]

    for i in range(goal_record.shape[0]):
        progress_bar(i, goal_record.shape[0])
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
        trajectories_final_qc_pass.append(final_traj)

    # 提取 trajectories 的极限环部分
    trajectories_limit_ring_center = []
    seq_len_record = []
    for i in range(len(trajectories_final_qc_pass)):
        # print("trajectories_final_qc_pass[", i, "].shape: ", trajectories_final_qc_pass[i].shape)
        seq_len = trajectories_final_qc_pass[i].shape[0]
        seq_len_record.append(seq_len)

        # 筛选出 redundancy <= 2 的轨迹
        trj_len_hamming = np.sum(np.abs(trajectories_final_qc_pass[i][0] - trajectories_final_qc_pass[i][-1]))
        if seq_len - trj_len_hamming <= 1:
            trajectories_limit_ring_center.append(np.mean(neural_states[i,-2*seq_len:-1,:], axis=0))
    trajectories_limit_ring_center = np.array(trajectories_limit_ring_center)
    print("trajectories_limit_ring_center.shape: ", trajectories_limit_ring_center.shape)
    # print(trajectories_limit_ring_center)

    # 将 seq_len_record 绘制成直方图
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.hist(seq_len_record, bins=20, color='blue', label='seq_len', density=True)
    plt.show()

    # 使用不同的颜色将 rnn_limit_rings_of_best_estimation_centers_pca 中的所有数据进行可视化
    view_dim = [0,1,2]
    # view_dim = [3,4,5]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    for i in range(len(rnn_limit_rings_of_best_estimation_centers_pca)):
        ax.scatter(rnn_limit_rings_of_best_estimation_centers_pca[i][:,view_dim[0]], rnn_limit_rings_of_best_estimation_centers_pca[i][:,view_dim[1]], rnn_limit_rings_of_best_estimation_centers_pca[i][:,view_dim[2]], s=5, c='b')
    
    trajectories_limit_ring_center_pca = pca.transform(trajectories_limit_ring_center)
    ax.scatter(trajectories_limit_ring_center_pca[:,view_dim[0]], trajectories_limit_ring_center_pca[:,view_dim[1]], trajectories_limit_ring_center_pca[:,view_dim[2]], s=5, c='r')

    # 获取X轴的范围
    x_min, x_max = rnn_limit_rings_of_best_estimation_centers_pca[0][:,0].min(), rnn_limit_rings_of_best_estimation_centers_pca[0][:,0].max()
    x_min, x_max = x_min*1.5, x_max*1.5
    # 设置Y轴和Z轴的范围与X轴一致
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(x_min, x_max)
    ax.set_zlim(x_min, x_max)

    plt.show()

    # 逐个计算 trajectories_limit_ring_center 中的每个元素到 rnn_limit_rings_of_best_estimation_centers 所有元素的最短距离
    min_dist = []
    for i in range(trajectories_limit_ring_center.shape[0]):
        progress_bar(i, trajectories_limit_ring_center.shape[0])
        min_dist_i = 100000
        for j in range(rnn_limit_rings_of_best_estimation_center_mat.shape[0]):
            dist = np.linalg.norm(trajectories_limit_ring_center[i] - rnn_limit_rings_of_best_estimation_center_mat[j])
            if dist < min_dist_i:
                min_dist_i = dist
        min_dist.append(min_dist_i)

    min_dist = np.array(min_dist)
    print("min_dist.shape: ", min_dist.shape)

    # 生成两组完全随机的128维向量，每组向量一共10000个，向量的每个元素均匀分布在[-1,1]的范围内
    random_vectors_1 = np.random.uniform(-1, 1, size=(1000, 128))
    random_vectors_2 = np.random.uniform(-1, 1, size=(1000, 128))

    # 逐个计算 random_vectors_1 中的每个元素到 random_vectors_2 所有元素的最短距离
    min_dist_2 = []
    for i in range(len(random_vectors_1)):
        progress_bar(i, len(random_vectors_1))
        min_dist_i = 100000
        for j in range(len(random_vectors_2)):
            dist = np.linalg.norm(random_vectors_1[i] - random_vectors_2[j])
            if dist < min_dist_i:
                min_dist_i = dist
        min_dist_2.append(min_dist_i)

    min_dist_2 = np.array(min_dist_2)
    print("min_dist.shape: ", min_dist_2.shape)

    # 逐个计算 random_vectors_1 中的每个元素到 rnn_limit_rings_of_best_estimation_centers 所有元素的最短距离
    min_dist_3 = []
    for i in range(len(random_vectors_1)):
        progress_bar(i, len(random_vectors_1))
        min_dist_i = 100000
        for j in range(rnn_limit_rings_of_best_estimation_center_mat.shape[0]):
            dist = np.linalg.norm(random_vectors_1[i] - rnn_limit_rings_of_best_estimation_center_mat[j])
            if dist < min_dist_i:
                min_dist_i = dist
        min_dist_3.append(min_dist_i)

    min_dist_3 = np.array(min_dist_3)
    print("min_dist.shape: ", min_dist_3.shape)

    # 逐个计算 trajectories_limit_ring_center 中的每个元素到 random_vectors_2 所有元素的最短距离
    min_dist_4 = []
    for i in range(trajectories_limit_ring_center.shape[0]):
        progress_bar(i, trajectories_limit_ring_center.shape[0])
        min_dist_i = 100000
        for j in range(len(random_vectors_2)):
            dist = np.linalg.norm(trajectories_limit_ring_center[i] - random_vectors_2[j])
            if dist < min_dist_i:
                min_dist_i = dist
        min_dist_4.append(min_dist_i)

    min_dist_4 = np.array(min_dist_4)
    print("min_dist.shape: ", min_dist_4.shape)

    # 绘制直方图
    # plt.hist(min_dist, bins=100, color='blue', label='D< task, TR >', density=True)
    # plt.hist(min_dist_2, bins=100, color='red', label='D< random1, random2 >', density=True)
    # plt.hist(min_dist_3, bins=100, color='green', label='D< task, random >', density=True)
    # plt.hist(min_dist_4, bins=100, color='orange', label='D< TR, random >', density=True)

    # 使用 numpy 计算 min_dist 的直方图，bin size=100
    hist, bin_edges = np.histogram(min_dist, bins=100, density=True)
    hist1, bin_edges1 = np.histogram(min_dist_2, bins=100, density=True)
    hist2, bin_edges2 = np.histogram(min_dist_3, bins=100, density=True)
    hist3, bin_edges3 = np.histogram(min_dist_4, bins=100, density=True)

    # 将这些直方图归一化到百分比
    hist = hist / np.sum(hist)
    hist1 = hist1 / np.sum(hist1)
    hist2 = hist2 / np.sum(hist2)
    hist3 = hist3 / np.sum(hist3)

    # 使用柱状图 将 hist-hist3 绘制出来
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.bar(bin_edges[:-1], hist, width=0.05, color='blue', label='D< task, TR >')
    ax.bar(bin_edges1[:-1], hist1, width=0.05, color='red', label='D< random1, random2 >')
    ax.bar(bin_edges2[:-1], hist2, width=0.05, color='green', label='D< task, random >')
    ax.bar(bin_edges3[:-1], hist3, width=0.05, color='orange', label='D< TR, random >')

    # 添加标题和图例
    plt.title('Histogram Comparison')
    plt.legend()

    # 显示图形
    plt.show()


if __name__ == "__main__":
    main()
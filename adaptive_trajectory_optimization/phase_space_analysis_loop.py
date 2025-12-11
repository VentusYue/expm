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
from sklearn.manifold import TSNE
import random
from sklearn.decomposition import PCA
from matplotlib.animation import FuncAnimation
from sklearn.cluster import KMeans
from scipy.spatial import distance
import threading

# analysis of phase space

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

# 全局变量，用于存储和图像显示线程交互的数据
class imgview:
    global_image = None
    imgview_exit = False
    trajectory = []
    focus_i = 0
    traj_i = 0
    start_i = 0
    goal_i = 0

imgview_data = imgview()

# 定义一个函数，用于在独立线程中显示图像
def show_image():
    grid_size_display = 20
    while not imgview_data.imgview_exit:
        # 检查全局变量是否有图像
        if imgview_data.global_image is not None:
            img = np.copy(imgview_data.global_image)
            start_x = imgview_data.trajectory[imgview_data.start_i][0]
            start_y = imgview_data.trajectory[imgview_data.start_i][1]
            cv2.circle(img, (start_y * grid_size_display + int(grid_size_display/2), start_x * grid_size_display + int(grid_size_display/2)), 7, (0, 0, 150), -1, cv2.LINE_AA)
            end_x = imgview_data.trajectory[imgview_data.goal_i][0]
            end_y = imgview_data.trajectory[imgview_data.goal_i][1]
            cv2.circle(img, (end_y * grid_size_display + int(grid_size_display/2), end_x * grid_size_display + int(grid_size_display/2)), 7, (0, 150, 0), -1, cv2.LINE_AA)

            # 显示图像
            cv2.imshow("Image", img)
            key = cv2.waitKey(1)
            if key == ord('a'):
                imgview_data.focus_i -= 1
                print("imgview_data.focus_i: ", imgview_data.focus_i)
            elif key == ord('d'):
                imgview_data.focus_i += 1
                print("imgview_data.focus_i: ", imgview_data.focus_i)
        else:
            # 图像还未产生，等待100毫秒
            time.sleep(0.1)

def get_intrinsic_pc():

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
    parser.add_argument("--start_i", type=int, default=rpl_config.start_i)
    parser.add_argument("--end_i", type=int, default=rpl_config.end_i)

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
    rpl_config.start_i = args.start_i
    rpl_config.end_i = args.end_i

    """ load model
    """
    params = load_weights(rpl_config.model_pth)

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

    n_samples = 5000
    k1 = npr.randint(0, 1000000)
    rnn_state = model.initial_state_rnd(n_samples, k1)
    rnn_state_old = rnn_state.copy()
    diff = jnp.abs(rnn_state - rnn_state_old)
    rnn_state_old = rnn_state.copy()
    diff_norm = jnp.linalg.norm(diff, axis=1)
    diff_norm_old = diff_norm.copy()
    norm_std = diff_norm.copy()

    rnn_state_init = rnn_state.copy()

    obs_zero = jnp.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0] for i in range(n_samples)])

    rnn_state_trajectory = []

    for t in range(rpl_config.life_duration):

        if t == rpl_config.probe_point:
            rnn_state_init = rnn_state.copy()

        progress_bar(t, rpl_config.life_duration)

        """ model forward 
        """
        rnn_state, y1 = model_forward(params, rnn_state, obs_zero, model)
        diff = jnp.abs(rnn_state - rnn_state_old)
        rnn_state_old = rnn_state.copy()
        diff_norm = jnp.linalg.norm(diff, axis=1)
        norm_std = 0.4 * jnp.abs(diff_norm - diff_norm_old) + 0.6 * norm_std
        diff_norm_old = diff_norm.copy()

        rnn_state_trajectory.append(np.array(rnn_state).copy())
            
    print(rnn_state.shape)
    print(norm_std.shape)
    rnn_state_np = np.array(rnn_state)

    # 对 rnn_state_np 进行 PCA
    pca = PCA()
    pca.fit(rnn_state_np)

    rnn_state_np_pca = pca.transform(rnn_state_np)

    # 创建KMeans对象，指定聚类数为4
    kmeans = KMeans(n_clusters=4)
    # 对rnn_state_np_pca进行聚类
    kmeans.fit(rnn_state_np_pca)
    # 获取聚类中心的坐标
    cluster_centers = kmeans.cluster_centers_

    return pca, cluster_centers

def main():

    global imgview_data

    # # 创建一个独立线程，并启动它
    # image_thread = threading.Thread(target=show_image)
    # image_thread.start()

    intrinsic_pca, cluster_centers = get_intrinsic_pc()
    # print(intrinsic_pca.explained_variance_ratio_)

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
    parser.add_argument("--start_i", type=int, default=rpl_config.start_i)
    parser.add_argument("--end_i", type=int, default=rpl_config.end_i)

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
    rpl_config.start_i = args.start_i
    rpl_config.end_i = args.end_i

    landscapes, states, goals = [], [], []
    
    landscape_, state_, goal_ = load_task(rpl_config.task_pth, display=False)

    landscapes.append(landscape_)
    states.append(state_)
    goals.append(goal_)

    states = jnp.array(states)
    goals = jnp.array(goals)

    """ load model
    """
    params = load_weights(rpl_config.model_pth)

    # get elements of params
    tree_leaves = jax.tree_util.tree_leaves(params)
    for i in range(len(tree_leaves)):
        print("shape of leaf ", i, ": ", tree_leaves[i].shape)

    bias1 = np.array(tree_leaves[0])
    mat1 = np.array(tree_leaves[1])
    print("mat1.shape: ", mat1.shape)

    mat_obs = np.array(tree_leaves[1])[128:137,:]
    mat_intr = np.array(tree_leaves[1])[0:128,:]
    print("mat_obs.shape: ", mat_obs.shape)

    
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

    print("shape of concat_obs: ", concat_obs[0].shape)

    rnn_state = model.initial_state(GE.num_envs)
    step_count = 0
    trajectories = []
    goal_record = []
    HS_trajectory = []
    IPFs = []
    intr_field = []

    for t in range(rpl_config.life_duration):

        progress_bar(t, rpl_config.life_duration)

        step_count += 1

        # 将rnn_state[0]和concat_obs[0]拼接成一个新的向量
        new_vector = np.concatenate((rnn_state[0], concat_obs[0]))
        # 将新向量与mat1相乘，得到长度为128的向量
        result_vector = np.dot(new_vector, mat1) + bias1
        result_vector = np.tanh(result_vector)
        intr_vector = np.dot(rnn_state[0], mat_intr) + bias1
        intr_vector = np.tanh(intr_vector)

        IPF = result_vector - intr_vector
        IPFs.append(IPF)
        intr_field.append(intr_vector - rnn_state[0])

        trajectories.append(np.array(GE.batched_states[0]))
        HS_trajectory.append(np.array(rnn_state[0]))
        goal_record.append(GE.batched_goal_reached[0])

        """ model forward and step the env
        """
        rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
        batched_actions = get_action_vmap(y1)
        batched_goal_reached, concat_obs = GE.step(batched_actions, reset=False)

    img = GE.render2()
    imgview_data.global_image = img
    imgview_data.trajectory = trajectories

    print("shape of trajectories: ", np.array(trajectories).shape)
    print("shape of goal_record: ", np.array(goal_record).shape)
    print("shape of rnn_state: ", rnn_state.shape)
    print("shape of HS_trajectory: ", np.array(HS_trajectory).shape)

    HS_pca = intrinsic_pca.transform(np.array(HS_trajectory))
    IPF_pca = intrinsic_pca.transform(np.array(IPFs) + intrinsic_pca.mean_)
    intr_pca = intrinsic_pca.transform(np.array(intr_field) + intrinsic_pca.mean_)

    HS_pca_3d = HS_pca[:, :3]
    cluster_centers_3d = cluster_centers[:, :3]
    cluster_radius = 2.5
    cluster_points = []
    proximity_threshold = 0.1
    min_traj_len = 5
    max_traj_len = 15

    for i in range(cluster_centers_3d.shape[0]):
        # 提取 cluster_centers_3d[i] 附近 cluster_radius 范围内的所有点
        cluster_center = cluster_centers_3d[i]
        cluster_center = np.expand_dims(cluster_center, axis=0)
        dist = np.linalg.norm(HS_pca_3d - cluster_center, axis=1)
        idx = np.where(dist < cluster_radius)[0]
        cluster_points.append(HS_pca_3d[idx])
        print("shape of cluster_points: ", cluster_points[i].shape)

    prox_pairs = []

    for i in range(len(cluster_points)):
        # 计算所有点对之间的距离
        dist_matrix = np.zeros((cluster_points[i].shape[0], cluster_points[i].shape[0]))
        for j in range(cluster_points[i].shape[0]):
            for k in range(cluster_points[i].shape[0]):
                dist_matrix[j, k] = np.linalg.norm(cluster_points[i][j] - cluster_points[i][k])
        # 找到距离小于0.5的点对
        pairs = np.where(dist_matrix < proximity_threshold)
        # 筛选出序号相差大于5的点对
        valid_pairs = []
        for j in range(len(pairs[0])):
            if pairs[1][j] - pairs[0][j] > min_traj_len and pairs[1][j] - pairs[0][j] < max_traj_len:
                valid_pairs.append(j)
        valid_pairs = np.array(valid_pairs)
        print("shape of pairs:", np.array(valid_pairs).shape)

        valid_pairs_list = []

        # 输出符合条件的点对
        for j in range(len(valid_pairs)):
            idx1 = pairs[0][valid_pairs[j]]
            idx2 = pairs[1][valid_pairs[j]]
            # print("Valid pair found: ({}, {})".format(idx1, idx2))
            valid_pairs_list.append([cluster_points[i][idx1], cluster_points[i][idx2]])

        prox_pairs.append(valid_pairs_list)

    user_input = input("请输入一个0-9的序号:")
    # 将输入的字符串转换为整数
    user_number = int(user_input)

    prox_pair = prox_pairs[user_number]

    print("shape of prox_pair: ", np.array(prox_pair).shape)

    prox_pair_ids = []
    for i in range(len(prox_pair)):
        pair = []
        for j in range(HS_pca_3d.shape[0]):
            if np.array_equal(HS_pca_3d[j], prox_pair[i][0]):
                pair.append(j)
            elif np.array_equal(HS_pca_3d[j], prox_pair[i][1]):
                pair.append(j)
        if pair[1]-pair[0]>min_traj_len and pair[1]-pair[0]<max_traj_len:
            prox_pair_ids.append(pair)

    print("shape of prox_pair_ids: ", np.array(prox_pair_ids).shape)

    user_input = input("请输入一个序号:")
    # 将输入的字符串转换为整数
    user_number = int(user_input)

    # 寻找 prox_pair[0][0] 和 prox_pair[0][1] 在 HS_pca_3d 中的序号
    prox_pair_idx = [prox_pair_ids[user_number][0],prox_pair_ids[user_number][1]]
    
    print("prox_pair_idx: ", prox_pair_idx)

    # 在地图上标出地图空间的起点终点位置
    imgview_data.start_i = prox_pair_idx[0]
    imgview_data.goal_i = prox_pair_idx[1]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    # 计算每个点的颜色值
    colors = np.linspace(0, 1, len(HS_pca))
    ax.scatter(HS_pca[prox_pair_idx[0], 0], HS_pca[prox_pair_idx[0], 1], HS_pca[prox_pair_idx[0], 2], c='r', s=140)
    ax.scatter(HS_pca[prox_pair_idx[1], 0], HS_pca[prox_pair_idx[1], 1], HS_pca[prox_pair_idx[1], 2], c='g', s=140)
    # 绘制3D折线图，并为每个点设置颜色
    for i in range(len(HS_pca) - 1):
        ax.plot([HS_pca[i, 0], HS_pca[i+1, 0]], [HS_pca[i, 1], HS_pca[i+1, 1]], [HS_pca[i, 2], HS_pca[i+1, 2]], color=plt.cm.RdYlBu(colors[i]))
    plt.show()

    imgview_data.imgview_exit = True
    # image_thread.join()

    # 重新运行环境
    # GE.reward_free = False
    # set states of GE
    GE.batched_states = jnp.array([trajectories[prox_pair_idx[0]]])
    # set goals of GE
    GE.batched_goals = jnp.array([trajectories[prox_pair_idx[1]]])
    GE.init_batched_states, GE.init_batched_goals = jnp.copy(GE.batched_states), jnp.copy(GE.batched_goals)
    GE.batched_goal_reached = batch_compute_goal_reached(GE.batched_states, GE.batched_goals)
    GE.last_batched_goal_reached = jnp.copy(GE.batched_goal_reached)
    GE.concat_obs = get_ideal_obs_vmap(GE.batched_envs, GE.batched_states, GE.batched_goals, GE.last_batched_goal_reached)
    concat_obs = GE.concat_obs

    rnn_state = jnp.array([HS_trajectory[prox_pair_idx[0]]])

    for t in range(rpl_config.life_duration):

        progress_bar(t, rpl_config.life_duration)

        """ model forward and step the env
        """
        rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
        batched_actions = get_action_vmap(y1)
        batched_goal_reached, concat_obs = GE.step(batched_actions, reset=True)

        img = GE.render()
        cv2.imshow("Image2", img)
        key = cv2.waitKey(1)
        if key == ord('q'):
            break

if __name__ == "__main__":
    main()
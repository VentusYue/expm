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
import matplotlib.cm as cm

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

    n_samples = 1000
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

    # 将 rnn_state_trajectory 展开成 rnn_state_np 的形状
    rnn_state_trajectory_np = np.array(rnn_state_trajectory)
    rnn_state_trajectory_np = rnn_state_trajectory_np.reshape(-1, rnn_state_trajectory_np.shape[-1])
    print("shape of rnn_state_trajectory_np: ", rnn_state_trajectory_np.shape)

    # 对 rnn_state_np 进行 PCA
    pca = PCA()
    # pca.fit(rnn_state_np)
    pca.fit(rnn_state_trajectory_np)

    # 打印 variance ratio
    print(pca.explained_variance_ratio_)

    rnn_state_np_pca = pca.transform(rnn_state_np)

    # 创建KMeans对象，指定聚类数为4
    kmeans = KMeans(n_clusters=4)
    # 对rnn_state_np_pca进行聚类
    kmeans.fit(rnn_state_np_pca)
    # 获取聚类中心的坐标
    cluster_centers = kmeans.cluster_centers_

    return pca, cluster_centers


def main():
    
    seq_len = 15
    
    n_samples = 1000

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
    parser.add_argument("--seq_len", type=int, default=15)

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
    seq_len = args.seq_len

    """ load model
    """
    params = load_weights(rpl_config.model_pth)
    
    arrow_length = 1
    arrow_list = np.array([[arrow_length, 0], [-arrow_length, 0], [0, arrow_length], [0, -arrow_length], [0, 0]])

    nn_type = ''
    if rpl_config.nn_type == "vanilla":
        nn_type = "vanilla"
    elif rpl_config.nn_type == "gru":
        nn_type = "gru"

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

    binary_list, arrow_list = np.array(binary_list), np.array(arrow_list)

    def make_obs_img(obs_int):
        # 将形状为 (10,) 的 obs 裁减掉最后一位，变成形状为 (9,) 的 obs
        obs = obs_int[:-1]
        # 将 obs 转换为形状为 (3, 3) 的 numpy 数组
        obs = obs.reshape((3, 3))
        
        # 将 obs 中的 1 替换为 255
        obs = (1-obs) * 255
        # 将 obs 转换为形状为 (3, 3, 1) 的 numpy 数组
        obs = obs.reshape((3, 3, 1))
        # 将 obs 转换为形状为 (3, 3, 3) 的 numpy 数组
        obs = np.concatenate((obs, obs, obs), axis=2)
        # 将 obs 转换为 opencv 的8比特图像格式
        obs = obs.astype(np.uint8)
        # 将 obs 转换为形状为 (60, 60, 3) 的 numpy 数组
        obs = cv2.resize(obs, (60, 60), interpolation=cv2.INTER_NEAREST)
        # 在 obs 上绘制 3x3 的灰色网格
        for i in range(1, 3):
            cv2.line(obs, (0, i*20), (60, i*20), (100, 100, 100), 1)
            cv2.line(obs, (i*20, 0), (i*20, 60), (100, 100, 100), 1)
        # 在 obs 的边缘绘制灰色边框
        cv2.rectangle(obs, (0, 0), (59, 59), (100, 100, 100), 1)
        return obs

    # get elements of params
    tree_leaves = jax.tree_util.tree_leaves(params)
    for i in range(len(tree_leaves)):
        print("shape of leaf ", i, ": ", tree_leaves[i].shape)
    
    """ load task trajectories
    """
    slice_fn = "_" + nn_type + "_" + str(seq_len)
    # slice_fn = "_" + "vanilla" + "_" + str(seq_len)
    
    # 载入随机的切片数据
    trajectories = np.load("./logs/tracelet_slices"+slice_fn+".npy")
    obs_record = np.load("./logs/obs_slices"+slice_fn+".npy")
    action_slices = np.load("./logs/action_slices"+slice_fn+".npy")

    # # 载入真实 task 的最优路径切片数据
    # trajectories = np.load("./logs/real_task_slices/tracelet_slices"+slice_fn+".npy")
    # obs_record = np.load("./logs/real_task_slices/obs_slices"+slice_fn+".npy")
    # action_slices = np.load("./logs/real_task_slices/action_slices"+slice_fn+".npy")

    print("shape of trajectories: ", trajectories.shape)
    print("shape of obs_record: ", obs_record.shape)
    print("shape of action_slices: ", action_slices.shape)

    # 载入 er9 数据
    er9_data = np.load("./logs/e_r9_data_gru.npz")
    er9_rnn_state_trajectory_set = er9_data["rnn_state_trajectory_set"]
    er9_tracelet_slices1 = er9_data["tracelet_slices1"]
    er9_tracelet_slices2 = er9_data["tracelet_slices2"]
    er9_tracelet_slices3 = er9_data["tracelet_slices3"]
    er9_tracelet_slices4 = er9_data["tracelet_slices4"]
    er9_tracelet_slices5 = er9_data["tracelet_slices5"]
    er9_seq_len = er9_data["seq_len"]
    er9_collect_capacity = er9_data["collect_capacity"]

    er9_tracelets = [er9_tracelet_slices1[0], er9_tracelet_slices2[0], er9_tracelet_slices3[0], er9_tracelet_slices4[0], er9_tracelet_slices5[0]]
    er9_tracelets = np.array(er9_tracelets)
    print("shape of er9_tracelets: ", er9_tracelets.shape)

    # 寻找一条最匹配的路径
    trace_pairs = []
    for i in range(er9_tracelets.shape[0]):
        er9_tracelet = er9_tracelets[i]
        er9_tracelet = er9_tracelet - er9_tracelet[0]
        min_diff = 1000
        min_diff_id = 0
        for j in range(trajectories.shape[0]):
            trajectory = trajectories[j]
            trajectory = trajectory - trajectory[0]
            diff = np.sum(np.abs(er9_tracelet - trajectory))
            if diff < min_diff:
                min_diff = diff
                min_diff_id = j
        trace_pairs.append([i, min_diff_id])
    # 随机选中一个 trace_pairs
    trace_pair_rnd = trace_pairs[np.random.randint(0, len(trace_pairs))]

    """ 分割最终的循环路径
    """
    # 定义最终轨迹为：一条轨迹中最后一次 goal（包含） 到前一次 goal的下一步（包含）之间的轨迹
    # 将所有 qc_pass 的最终轨迹提取出来
    trajectories_final_qc_pass = trajectories.tolist()
    obs_seq_final_qc_pass = obs_record.tolist()
    
    # 将 obs_seq_final_qc_pass 中的每一个元素转化为其在 binary_list 列表中对应元素的编号
    obs_seq_final_qc_pass_binary = []
    for obs_seq in obs_seq_final_qc_pass:
        obs_seq_binary = []
        for obs in obs_seq:
            # 查找 obs 在 binary_list 中的序号
            index_ = np.argwhere(np.all(obs == binary_list, axis=1))
            obs_seq_binary.append(index_[0][0])
        obs_seq_final_qc_pass_binary.append(obs_seq_binary)

    # 测试
    # rnd_index = np.random.randint(0, len(trajectories_final_qc_pass))
    rnd_index = trace_pair_rnd[1]

    # rnd_index = 113

    print("rnd_index: ", rnd_index)
    
    """ action list
    """
    action_list = jnp.array([[0, 1], [0, -1], [1, 0], [-1, 0], [0, 0]])

    """ step physics
    """
    @partial(jax.jit)
    def step_physics_one_grid(position, action, action_list):
        position_next = position + action_list[action]
        return position_next
    step_physics_one_grid_vmap = jax.vmap(step_physics_one_grid, in_axes=(0, 0, None))
    
    """ create agent
    """
    if rpl_config.nn_type == "vanilla":
        model = RNN(hidden_dims = rpl_config.nn_size)
    elif rpl_config.nn_type == "gru":
        model = GRU(hidden_dims = rpl_config.nn_size)

    best_fit_initial_state = 0
    min_diff = 10000
    minimum_index = 0
    minimum_index_set = []

    rnn_state_trajectory = []

    for k in range(1):

        k1 = npr.randint(0, 1000000)
        rnn_state = model.initial_state_rnd(n_samples, k1)

        rnn_state_initial = rnn_state.copy()

        obs_zero = jnp.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0] for i in range(n_samples)])

        rnn_state_trajectory = []
        actions_trajectory = []

        random_integers = obs_seq_final_qc_pass_binary[rnd_index]

        random_integers_i = 0
        def update_random_integers_i():
            nonlocal random_integers_i
            nonlocal seq_len
            random_integers_i += 1
            random_integers_i %= seq_len
        
        tracelets = []
        tracelet = []
        actionlets = []
        actionlet = []

        """ run forced dynamics
        """
        for t in range(rpl_config.life_duration):

            if t == rpl_config.probe_point:
                rnn_state_init = rnn_state.copy()

            progress_bar(t, rpl_config.life_duration)

            tracelet.append(np.array(rnn_state).copy())
            if random_integers_i == seq_len-1:
                tracelets.append(tracelet.copy())
                tracelet.clear()

            random_obs = binary_list[random_integers[random_integers_i]]
            obs_zero = jnp.array([random_obs for i in range(n_samples)])

            """ model forward 
            """
            rnn_state, y1 = model_forward(params, rnn_state, obs_zero, model)
            actions = get_action_vmap(y1)

            rnn_state_trajectory.append(np.array(rnn_state).copy())
            actions_trajectory.append(np.array(actions).copy())
            update_random_integers_i()

            actionlet.append(actions.copy())
            if random_integers_i == seq_len-1:
                actionlets.append(actionlet.copy())
                actionlet.clear()

        actionlets = actionlets[1:-2]
        actionlets = np.array(actionlets)
        print("shape of actionlets: ", actionlets.shape)
        # 将 actionlets 的第2维和第3维交换
        actionlets = np.swapaxes(actionlets, 1, 2)
        print("shape of actionlets: ", actionlets.shape)

        actionlets_limit_cycle = actionlets[-2]
        print("shape of actionlets: ", actionlets_limit_cycle.shape)

        """ 逐个检测 action 序列和原始数据的相似度
        """
        action_slice = action_slices[rnd_index]
        diff = []

        # # 将 action_slice 向前滚动一位
        # action_slice = np.roll(action_slice, -1, axis=0)

        for i in range(actionlets_limit_cycle.shape[0]):
            actionlet = actionlets_limit_cycle[i]

            # 计算 actionlet 和 action_slice 中不同元素的个数
            diff_n_elements = np.sum(actionlet != action_slice)

            diff.append(diff_n_elements)
        diff = np.array(diff)
        print("min diff: ", np.min(diff))
        
        if min_diff > np.min(diff):
            min_diff = np.min(diff)
            minimum_index = np.argmin(diff)
            best_fit_initial_state = rnn_state_initial[minimum_index].copy()
            minimum_index_set = np.argwhere(diff == np.min(diff)).flatten().tolist()

        if min_diff <= 2.0:
            break

    if min_diff > seq_len//3:
        exit(0)

    print("minimum_index_set: ", minimum_index_set)
    print("minimum_index: ", minimum_index)

    print("shape of diff: ", diff.shape)
    # 将 diff 归一化到 [0, 1] 范围内
    diff_norm = (diff - np.min(diff)) / (np.max(diff) - np.min(diff))

    rnn_state_trajectory = np.array(rnn_state_trajectory)
    # 交换 rnn_state_trajectory 的第1维和第2维
    rnn_state_trajectory = np.swapaxes(rnn_state_trajectory, 0, 1)
    print("shape of rnn_state_trajectory: ", rnn_state_trajectory.shape)

    # 将 rnn_state_trajectory 的第1、2维合并
    rnn_state_trajectory_selected = rnn_state_trajectory #[minimum_index_set]
    rnn_state_trajectory_ = rnn_state_trajectory_selected.reshape(-1, rnn_state_trajectory_selected.shape[-1])
    print("shape of rnn_state_trajectory: ", rnn_state_trajectory_.shape)

    # 对 rnn_state_trajectory_ 进行 PCA
    pca = PCA()
    pca.fit(rnn_state_trajectory_)
    # rnn_state_trajectory_pca = pca.transform(rnn_state_trajectory_)

    # 定义颜色映射范围
    cmap = cm.get_cmap('RdYlGn')  # 使用 RdYlGn 颜色映射，范围从红色到黄色再到绿色
    cmap = cmap.reversed()  # 反转颜色映射的顺序

    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # for i in range(rnn_state_trajectory.shape[0]):
    #     rnn_state_trajectory_pca = pca.transform(rnn_state_trajectory[i])

    #     # 根据 diff[i] 的值计算颜色索引
    #     color_index = diff_norm[i]  # 将 diff[i] 归一化到 [0, 1] 范围内
    #     color = cmap(color_index)  # 根据归一化后的值获取对应的颜色
    #     if i in minimum_index_set:
    #         alpha = 1
    #     else:
    #         alpha = 0.1

    #     # 绘制 rnn_state_trajectory_pca 的前三维，并设置颜色和透明度
    #     ax.plot(rnn_state_trajectory_pca[-seq_len*2:-1, 0], rnn_state_trajectory_pca[-seq_len*2:-1, 1], rnn_state_trajectory_pca[-seq_len*2:-1, 2], c=color, alpha=alpha)

    # # 调整子图之间的间距和位置
    # plt.subplots_adjust(left=0.3, right=0.7)

    # # 绘制颜色标度条，将 diff 的最小值和最大值对应的颜色绘制出来
    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=np.min(diff), vmax=np.max(diff)))
    # sm._A = []
    # # 创建颜色标度条，并获取轴对象
    # cbar = plt.colorbar(sm)
    # cbar.ax.set_title("difference between action sequence and ground truth")  # 设置标题

    # plt.show()

    # 处理 er9 数据
    rnn_state_trajectory_set0 = er9_rnn_state_trajectory_set.copy()
    rnn_state_trajectory_ = rnn_state_trajectory_set0.reshape(-1, rnn_state_trajectory_set0.shape[-1])
    print("shape of rnn_state_trajectory_: ", rnn_state_trajectory_.shape)

    # 对 rnn_state_trajectory_ 进行 PCA
    pca = PCA()
    pca.fit(rnn_state_trajectory_)

    # 随机定义五种颜色，用于后续的 plt 绘制
    colors = ["red", "green", "blue", "orange", "purple"]

    # 创建一个包含两个子图的图形
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121, projection='3d')  # 3D plot
    ax2 = fig.add_subplot(122)  # 2D plot

    # 绘制第一个图形
    for i in range(5):
        for ii in range(er9_collect_capacity):
            rnn_state_trajectory_pca = pca.transform(er9_rnn_state_trajectory_set[i*er9_collect_capacity + ii])
            ax1.plot(rnn_state_trajectory_pca[-seq_len*2:-1, 0], rnn_state_trajectory_pca[-seq_len*2:-1, 1], rnn_state_trajectory_pca[-seq_len*2:-1, 2], c=colors[i], alpha=0.5)
    for i in range(rnn_state_trajectory.shape[0]):
        rnn_state_trajectory_pca = pca.transform(rnn_state_trajectory[i])

        # 根据 diff[i] 的值计算颜色索引
        color_index = diff_norm[i]  # 将 diff[i] 归一化到 [0, 1] 范围内
        color = cmap(color_index)  # 根据归一化后的值获取对应的颜色
        if i in minimum_index_set:
            alpha = 1
        else:
            alpha = 0.1

        # 绘制 rnn_state_trajectory_pca 的前三维，并设置颜色和透明度
        ax1.plot(rnn_state_trajectory_pca[-seq_len*2:-1, 0], rnn_state_trajectory_pca[-seq_len*2:-1, 1], rnn_state_trajectory_pca[-seq_len*2:-1, 2], c=color, alpha=alpha)

    # 绘制第二个图形
    ax2.plot(er9_tracelet_slices1[0, :, 0], er9_tracelet_slices1[0, :, 1], c=colors[0])
    ax2.plot(er9_tracelet_slices2[0, :, 0], er9_tracelet_slices2[0, :, 1], c=colors[1])
    ax2.plot(er9_tracelet_slices3[0, :, 0], er9_tracelet_slices3[0, :, 1], c=colors[2])
    ax2.plot(er9_tracelet_slices4[0, :, 0], er9_tracelet_slices4[0, :, 1], c=colors[3])
    ax2.plot(er9_tracelet_slices5[0, :, 0], er9_tracelet_slices5[0, :, 1], c=colors[4])

    # 调整子图之间的间距
    plt.subplots_adjust(wspace=0.3)

    # 显示图形
    plt.show()

    # 将 er9_tracelets[trace_pair_rnd[0]] 绘制成二维轨迹
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(er9_tracelets[trace_pair_rnd[0], :, 0], er9_tracelets[trace_pair_rnd[0], :, 1], c="red")
    plt.show()


if __name__ == "__main__":
    main()
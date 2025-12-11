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
    dir_path = "./data/adaptive_trajectory_optimization/task_envs_rnd/"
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

    rnn_state = model.initial_state(GE.num_envs)
    step_count = 0
    trajectories = []
    goal_record = []
    actions = []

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

        # img = GE.render(4699)
        # cv2.imshow("img", img)
        # cv2.waitKey(1)

    print("shape of trajectories: ", np.array(trajectories).shape)
    print("shape of goal_record: ", np.array(goal_record).shape)
    print("shape of rnn_state: ", rnn_state.shape)

    trajectories = jnp.transpose(np.array(trajectories), (1, 0, 2))
    print("shape of trajectories: ", trajectories.shape)

    @jax.jit
    def count_non_effective_actions(traj):
        # 计算相邻两个时间步的坐标是否相同
        NEA = jnp.all(traj[1:] == traj[:-1], axis=1)
        # 统计相同坐标的次数
        count = jnp.sum(NEA)
        return count, NEA
    
    count_non_effective_actions_vmap = jax.vmap(count_non_effective_actions, in_axes=0, out_axes=0)

    NEA_count, NEA = count_non_effective_actions_vmap(trajectories)
    print("shape of NEA_count: ", NEA_count.shape)
    print("shape of NEA: ", NEA.shape)
    print("NEA_count: ", jnp.mean(NEA_count))

    # NEA_mean = jnp.mean(NEA, axis=0)
    # # plot NEA_mean
    # plt.plot(NEA_mean)
    # plt.show()

    # return

    # switch the dimension1 and dimension2 of goal_record
    goal_record = np.array(goal_record).T
    print("shape of goal_record: ", goal_record.shape)
    actions = np.array(actions).T
    print("shape of actions: ", actions.shape)

    def qc_single_goal_record(record, log = False):

        # var_threshold = 10
        # optimization_scale = 2

        var_threshold = 1
        optimization_scale = 2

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
                if trial_len_var <= var_threshold and first_trial_len/trial_len >= optimization_scale:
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
    for i in range(goal_record.shape[0]):
        progress_bar(i, goal_record.shape[0])

        if i == 1587:
            print(GE.landscape_jnp[1587])
            print(GE.landscapes[1587])
            print(actions[1587])
            print("task : ",GE.init_batched_states[1587], GE.batched_goals[1587])
            qc_true, trial_len_var = qc_single_goal_record(goal_record[i], log=True)
        else:
            qc_true, trial_len_var = qc_single_goal_record(goal_record[i])
        
        if qc_true:
            n_qc_pass += 1
            qc_pass.append(i)
            trial_len_vars.append(trial_len_var)
        else:
            qc_fail.append(i)
    
    print("shape of qc_pass: ", np.array(qc_pass).shape)
    print("shape of qc_fail: ", np.array(qc_fail).shape)

    qc_pass_goals = GE.batched_goals[jnp.array(qc_pass)].copy()
    # qc_pass_goals = GE.init_batched_states[jnp.array(qc_pass)].copy()
    # qc_pass_goals = GE.batched_goals.copy()
    print("shape of qc_pass_goals: ", qc_pass_goals.shape)

    print("qc ratio: ", n_qc_pass / goal_record.shape[0])

    # print("NEA_count: ", jnp.mean(NEA_count[jnp.array(qc_pass)]))
    # plt.plot(NEA_mean[jnp.array(qc_pass)])
    # plt.show()

    # initial_states = np.array(states)[np.array(qc_pass)].copy()
    # terminal_states = np.array(goals)[np.array(qc_pass)].copy()

    # vectors = terminal_states - initial_states
    # plt.scatter(vectors[:, 0], vectors[:, 1])
    # plt.title('Vectors')
    # plt.xlabel('X')
    # plt.ylabel('Y')
    # plt.show()


    # # 对 rnn_state 进行降维
    # rnn_state_success = np.array(rnn_state)[np.array(qc_pass)].copy()
    # tsne = TSNE(n_components=2, random_state=0)
    # rnn_state_tsne = tsne.fit_transform(rnn_state_success)
    # plt.scatter(rnn_state_tsne[:, 0], rnn_state_tsne[:, 1])
    # plt.title('RNN State t-SNE')
    # plt.xlabel('Dimension 1')
    # plt.ylabel('Dimension 2')
    # plt.show()

    
    # # 创建一个三维画布
    # fig = plt.figure(figsize=(10, 10))
    # ax = fig.add_subplot(111, projection='3d')

    # # 将qc_pass_goals的坐标映射到100x100的画布上
    # x = np.array(qc_pass_goals[:, 0])
    # y = np.array(qc_pass_goals[:, 1])
    # z = np.zeros_like(x)

    # # 统计每个位置上的点的个数
    # for i in range(len(x)):
    #     count = jnp.sum((x == x[i]) & (y == y[i]))
    #     z[i] = count

    # # 绘制三维散点图
    # ax.scatter(x, y, z, c=z, cmap='viridis')

    # # 设置坐标轴标签
    # ax.set_xlabel('X')
    # ax.set_ylabel('Y')
    # ax.set_zlabel('Count')

    # # 显示图像
    # plt.show()

    ts_centered_env = []
    np_batched_goals = np.array(GE.batched_goals)
    np_batched_states = np.array(GE.init_batched_states)
    lb = 1
    ub = 10
    for i in range(len(qc_pass)):
        progress_bar(i, len(qc_pass))
        # # 寻找终点位置在 x>1 && x<8 && y>1 && y<8 的轨迹
        # if np_batched_goals[qc_pass[i]][0] > lb and np_batched_goals[qc_pass[i]][0] < ub and np_batched_goals[qc_pass[i]][1] > lb and np_batched_goals[qc_pass[i]][1] < ub:
        #     if np_batched_states[qc_pass[i]][0] > lb and np_batched_states[qc_pass[i]][0] < ub and np_batched_states[qc_pass[i]][1] > lb and np_batched_states[qc_pass[i]][1] < ub:
        #         ts_centered_env.append(qc_pass[i])
        ts_centered_env.append(qc_pass[i])

    # 将 ts_centered_env 按照 trial_len_vars 从小到大排序
    trial_len_vars = np.array(trial_len_vars)
    ts_centered_env = np.array(ts_centered_env)
    sorted_idx = np.argsort(trial_len_vars)
    ts_centered_env = ts_centered_env[sorted_idx]
    trial_len_vars = trial_len_vars[sorted_idx]

    with open("./logs/rf_pass_task.txt", "w") as f:
        for i, qc in enumerate(ts_centered_env):
            file_name = f"task_{qc}.json"
            trial_len_var = trial_len_vars[i]
            # f.write(file_name + ' '+ str(trial_len_var) + "\n")
            f.write(file_name + "\n")
            
if __name__ == "__main__":
    main()
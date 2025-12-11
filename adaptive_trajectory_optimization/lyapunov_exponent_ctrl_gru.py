from grid_env_ideal_obs_repeat_task_free_run_ctrl import *
from grid_agent import *
from checkpoint_utils import *
from maze_factory import *
from replay_config import *
import argparse
import json

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import matplotlib as mpl

import matplotlib.animation as animation
from sklearn.cluster import KMeans

from openTSNE import TSNE
from sklearn.manifold import Isomap

@partial(jax.jit, static_argnums=(3,))
def model_forward(variables, state, x, model):
    """ forward pass of the model
    """
    return model.apply(variables, state, x)

@jit
def get_action(y):
    return jnp.argmax(y)
get_action_vmap = jax.vmap(get_action)

def rand_normal_like_tree(key: Any, params, std: float = 1.0, batch_shape: Tuple = ()):
    """Return a pytree like `params` where every element follows standard normal distribution
       May add a batch dim on parameters with batch_shape=(bs,)
    """
    num_vars = len(jax.tree_util.tree_leaves(params))
    treedef = jax.tree_util.tree_structure(params)

    all_keys = jax.random.split(key, num=num_vars)
    noise = jax.tree_util.tree_map(
        lambda g, k: std * jax.random.normal(k, shape= g.shape, dtype=g.dtype),
        params, jax.tree_util.tree_unflatten(treedef, all_keys))

    return noise


# load landscape and states from file
def load_task(pth = "./logs/task.json"):
    # open json file
    with open(pth, "r") as f:
        data = json.load(f)
        landscape = data["data"]
        state = data["state"]
        goal = data["goal"]
        print("state: ", state)
        print("goal: ", goal)
        print("landscape: ", landscape)
    return landscape, state, goal

event_type = ""
event_x = 0
event_y = 0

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

    # cv2.namedWindow("rnn_state_img", 0)
    # cv2.namedWindow("img", cv2.WINDOW_GUI_NORMAL)

    k1 = jax.random.PRNGKey(npr.randint(0, 1000000))

    """ load model
    """
    params = load_weights(rpl_config.model_pth)

    # make a random version of params with the same shape of params
    key = jax.random.PRNGKey(npr.randint(0, 1000000))
    params_r = rand_normal_like_tree(key, params, std=1.0, batch_shape=(1,))

    # get elements of params
    tree_leaves = jax.tree_util.tree_leaves(params)
    for i in range(len(tree_leaves)):
        print("shape of leaf ", i, ": ", tree_leaves[i].shape)
    
    leaf_1 = jnp.copy(tree_leaves[1])
    leaf_3 = jnp.copy(tree_leaves[3])

    """ create landscape
    """
    random_task = True
    # check if file on rpl_config.task_pth exists
    if os.path.isfile(rpl_config.task_pth):
        random_task = False

    if random_task:
        landscape = generate_maze_pool(num_mazes=1, width=10, height=10)
        landscape = padding_landscapes(landscape, width=12, height=12)
    else:
        landscape, state, goal = load_task(pth = rpl_config.task_pth)
        landscape = [landscape]

    print("landscape :")
    print(landscape)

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
    GE = GridEnv(landscapes = landscape, width = 12, height = 12, num_envs_per_landscape = 1)
    GE.reset()
    print("time taken to create envs: ", time.time() - start_time)

    if not random_task:
        # set states of GE
        GE.batched_states = GE.batched_states.at[0, 0].set(state[0])
        GE.batched_states = GE.batched_states.at[0, 1].set(state[1])
        # set goals of GE
        GE.batched_goals = GE.batched_goals.at[0, 0].set(goal[0])
        GE.batched_goals = GE.batched_goals.at[0, 1].set(goal[1])
        GE.init_batched_states, GE.init_batched_goals = jnp.copy(GE.batched_states), jnp.copy(GE.batched_goals)
        GE.batched_goal_reached = batch_compute_goal_reached(GE.batched_states, GE.batched_goals)
        GE.last_batched_goal_reached = jnp.copy(GE.batched_goal_reached)
        GE.concat_obs = get_ideal_obs_vmap(GE.batched_envs, GE.batched_states, GE.batched_goals, GE.last_batched_goal_reached)

    concat_obs = GE.concat_obs
    concat_obs_zero = jnp.zeros_like(concat_obs)
    batched_goal_reached_zero = jnp.zeros_like(GE.batched_goal_reached)

    rnn_state = model.initial_state(GE.num_envs)
    step_count = 0
    render_id = 0

    trajectory = []
    rnn_state_waterfall = []
    rnn_state_waterfall_new = []

    """ rnn state visualization
    """
    neuron_interval = 10
    neuron_interval1 = 6
    canvas_width = 400 + (rnn_state[0].shape[0]+4)*neuron_interval
    canvas_height = 900
    vanilla_vertical = 200
    contribution_height = 400
    # create a canvas to hold rnn_state visualization
    rnn_state_img0 = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

    step_by_step = False
    manual_action = 0

    lv_pop = [0, 1, 2, 3, 5, 7, 8, 9, 11, 12, 14, 15, 16, 17, 18, 19, 21, 23, 24, 26, 27, 29, 31, 32, 33, 36, 37, 40, 41, 42, 43, 44, 45, 47, 48, 49, 51, 52, 53, 55, 57, 61, 62, 65, 66, 67, 69, 70, 72, 74, 75, 76, 77, 80, 81, 82, 83, 84, 87, 88, 89, 90, 92, 93, 95, 96, 97, 98, 99, 103, 105, 106, 107, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 123, 124, 125, 126]
    lv_pop = [3, 5, 8, 14, 15, 16, 18, 19, 21, 23, 24, 26, 27, 29, 36, 39, 40, 44, 52, 53, 55, 65, 66, 69, 74, 75, 76, 77, 80, 81, 84, 89, 90, 92, 93, 95, 96, 98, 99, 104, 105, 106, 108, 109, 111, 112, 113, 115, 117, 118, 121, 123, 125, 126]
    lv_pop = [1, 3, 9, 10, 13, 16, 18, 19, 20, 21, 22, 23, 30, 31, 34, 37, 38, 39, 40, 41, 43, 45, 46, 49, 52, 55, 56, 57, 60, 61, 64, 65, 67, 71, 73, 74, 75, 76, 81, 82, 83, 84, 86, 88, 90, 94, 96, 97, 98, 99, 102, 103, 104, 105, 106, 109, 114, 116, 118, 119, 122, 126, 127]

    pca = PCA()
    pipe = Pipeline([('scaler', StandardScaler()), ('pca', pca)])

    quadrant_beleived_old = 0
    quadrant_list = []

    quadrant_beleived_old1 = 0
    quadrant_list1 = []

    test_period = rpl_config.life_duration
    goal_appear_time = max(500, test_period//2)

    # get original trajectory
    for t_ in range(test_period):

        step_count += 1

        """ model forward and step the env
        """
        rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
        # rnn_state, y1 = model_forward(params_r, rnn_state, concat_obs, model)
        batched_actions = get_action_vmap(y1)
        batched_goal_reached, concat_obs = GE.step(batched_actions)

        # print(concat_obs)

        rnn_state_waterfall.append(rnn_state[0].tolist())

        # compute the variance of rnn_state_waterfall in a window of 20 steps
        rnn_state_window = rnn_state_waterfall[-20:]
        rnn_state_window_var = np.var(rnn_state_window, axis=0)

        # print("rnn_state_window_var: ", rnn_state_window_var)
        # print("")
        # print("sim_to_features: ", sim_to_feature0, sim_to_feature1, sim_to_feature2, sim_to_feature3)

    rnn_state = model.initial_state(GE.num_envs)
    # rnn_state = rnn_state.at[0,0].set(0.01)

    GE.reset()
    # set states of GE
    GE.batched_states = GE.batched_states.at[0, 0].set(state[0])
    GE.batched_states = GE.batched_states.at[0, 1].set(state[1])
    # set goals of GE
    GE.batched_goals = GE.batched_goals.at[0, 0].set(goal[0])
    GE.batched_goals = GE.batched_goals.at[0, 1].set(goal[1])
    GE.init_batched_states, GE.init_batched_goals = jnp.copy(GE.batched_states), jnp.copy(GE.batched_goals)
    GE.batched_goal_reached = batch_compute_goal_reached(GE.batched_states, GE.batched_goals)
    GE.last_batched_goal_reached = jnp.copy(GE.batched_goal_reached)
    GE.concat_obs = get_ideal_obs_vmap(GE.batched_envs, GE.batched_states, GE.batched_goals, GE.last_batched_goal_reached)
    concat_obs = GE.concat_obs

    goal_signal = []

    # get perturbed trajectory
    for t_ in range(test_period):
            
        step_count += 1

        """ model forward and step the env
        """
        rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
        # rnn_state, y1 = model_forward(params_r, rnn_state, concat_obs, model)
        batched_actions = get_action_vmap(y1)
        # if t_ < goal_appear_time:
        #     batched_goal_reached, concat_obs = GE.step(batched_actions, reset = False)
        #     goal_signal.append(0)
        # elif t_ >= goal_appear_time:
        batched_goal_reached, concat_obs = GE.step(batched_actions, reset = True)
        if batched_goal_reached[0] == 1:
            goal_signal.append(1)
        else:
            goal_signal.append(0)

        rnn_state_waterfall_new.append(rnn_state[0].tolist())

        # compute the variance of rnn_state_waterfall in a window of 20 steps
        rnn_state_window = rnn_state_waterfall[-20:]
        rnn_state_window_var = np.var(rnn_state_window, axis=0)

        # print("rnn_state_window_var: ", rnn_state_window_var)
        # print("")

    # plot goal_signal
    plt.figure()
    plt.plot(goal_signal)
    plt.show()

    rnn_state_waterfall = np.array(rnn_state_waterfall)
    rnn_state_waterfall_new = np.array(rnn_state_waterfall_new)

    # # take the element of 0-128 which is not lv_pop to form hv_pop
    # hv_pop = []
    # for i in range(128):
    #     if i not in lv_pop:
    #         hv_pop.append(i)

    # # extract the items in the rnn_state_waterfall with idx in lv_pop
    # rnn_state_waterfall1 = []
    # rnn_state_waterfall_new1 = []
    # for s in rnn_state_waterfall:
    #     rnn_state_waterfall1.append(s[hv_pop])
    # for s in rnn_state_waterfall_new:
    #     rnn_state_waterfall_new1.append(s[hv_pop])
    # rnn_state_waterfall = np.array(rnn_state_waterfall1)
    # rnn_state_waterfall_new = np.array(rnn_state_waterfall_new1)

    # do PCA on rnn_state_waterfall
    def colorFader(c1,c2,mix=0): #fade (linear interpolate) from color c1 (at mix=0) to c2 (mix=1)
        c1=np.array(mpl.colors.to_rgb(c1))
        c2=np.array(mpl.colors.to_rgb(c2))
        return mpl.colors.to_hex((1-mix)*c1 + mix*c2)
    c1='red' #blue
    c2='blue' #green

    pca = PCA()  
    pca.fit(np.array(rnn_state_waterfall_new))

    # xt = pca0.transform(np.array(rnn_state_waterfall)) 
    # xt1 = pca0.transform(np.array(rnn_state_waterfall_new))

    xt = pca.transform(np.array(rnn_state_waterfall))
    xt1 = pca.transform(np.array(rnn_state_waterfall_new))

    print("shape of xt1: ", xt1.shape)

    k1 = 0
    k2 = 1
    k3 = 2

    fig = plt.figure()
    ax = plt.axes(projection='3d')
    n = len(rnn_state_waterfall)-1
    for i in range(0,n):
        # ax.plot([xt[i, k1], xt[i+1, k1]], [xt[i, k2], xt[i+1, k2]], [xt[i, k3], xt[i+1, k3]], color=colorFader(c1,c2,i/n), linewidth = 1)
        ax.plot([xt1[i, k1], xt1[i+1, k1]], [xt1[i, k2], xt1[i+1, k2]], [xt1[i, k3], xt1[i+1, k3]], color=colorFader(c1,c2,i/n), linewidth = 1)

    line, = ax.plot([], [], [], 'ro', markersize=10)
    # set line color
    line.set_color('red')
    line.set_markevery([])
    line1, = ax.plot([], [], [], 'ro', markersize=10)
    # set line color
    line1.set_color('red')
    line1.set_markevery([])
    
    # 动画更新函数 
    def animate(i): 
        # line.set_data(xt[i:i+1, k1], xt[i:i+1, k2])
        # line.set_3d_properties(xt[i:i+1, k3])
        # line.set_markevery([0])

        line1.set_data(xt1[i:i+1, k1], xt1[i:i+1, k2])
        line1.set_3d_properties(xt1[i:i+1, k3])
        line1.set_markevery([0])
        if goal_signal[i] == 1:
            line1.set_color('green')
        else:
            line1.set_color('red')
        return line,

    print("xt.shape[0]: ", xt.shape[0])
    ani = animation.FuncAnimation(fig, animate, frames=xt1.shape[0], interval=10, blit=False)

    plt.show()


if __name__ == "__main__":
    main()
from grid_env_ideal_obs_repeat_task import *
from grid_agent import *
from checkpoint_utils import *
from maze_factory import *
from replay_config import *
import argparse
import json
import matplotlib.pyplot as plt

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

@partial(jax.jit)
def compute_energy(rnn_state, params):

    

    pass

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

    cv2.namedWindow("rnn_state_img", 0)

    k1 = jax.random.PRNGKey(npr.randint(0, 1000000))

    """ load model
    """
    params = load_weights(rpl_config.model_pth)

    # get elements of params
    tree_leaves = jax.tree_util.tree_leaves(params)
    for i in range(len(tree_leaves)):
        print("shape of leaf ", i, ": ", tree_leaves[i].shape)
    
    leaf_1 = jnp.copy(tree_leaves[1])
    leaf_3 = jnp.copy(tree_leaves[3])

    # # convert leaf_1 to np array
    leaf_1_np = np.array(leaf_1[0:128,:])
    print("shape of leaf_1_np: ", leaf_1_np.shape)

    """ create agent
    """
    if rpl_config.nn_type == "vanilla":
        model = RNN(hidden_dims = rpl_config.nn_size)

    # hidden_state = model.initial_state(1)
    # rnn_state = jax.random.normal(k1, (1, model.hidden_dims))
    pth = "./logs/state0.json"
    with open(pth, "r") as f:
        data = json.load(f)
        rnn_state_json = data["data"]
    rnn_state = jnp.array([rnn_state_json])

    fake_obs = jnp.array([[0,0,0,0,0,0,0,0,0,0]])

    Energy_trace = []
    rnn_state_waterfall = []

    neuron_interval = 10
    canvas_width = (rnn_state[0].shape[0]+4)*neuron_interval
    canvas_height = 600
    output_horizontal = int(canvas_width/2)
    vanilla_vertical = 200
    output_vertical = int(canvas_height * 0.9)
    contribution_height = 400
    rnn_state_img0 = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    # visualize leaf_3
    max_w = jnp.max(jnp.abs(leaf_3))
    for i in range(leaf_3.shape[0]):
        for j in range(leaf_3.shape[1]):
            w_ = leaf_3[i][j]
            color = int((abs(w_)/max_w)*255)
            cv2.line(rnn_state_img0, (i*neuron_interval, vanilla_vertical), (j*neuron_interval + output_horizontal, output_vertical), (color, color, color), 1)

    for i in range(1000):

        rnn_state, y1 = model_forward(params, rnn_state, fake_obs, model)
        # print("hidden_state: ", hidden_state)

        E = -0.5 * rnn_state[0] @ leaf_1[0:rnn_state[0].shape[0]] @ rnn_state[0]
        print("E: ", E, "step: ", i)
        Energy_trace.append(E)

        rnn_state_waterfall.append(rnn_state[0].tolist())
        # compute the variance of rnn_state_waterfall in a window of 20 steps
        rnn_state_window = rnn_state_waterfall[-20:]
        rnn_state_window_var = np.var(rnn_state_window, axis=0)

        """ visualize concat_obs, rnn_state, y1
        """
        rnn_state_img = rnn_state_img0.copy()
        # visualize rnn_state on rnn_state_img as bar chart
        rnn_state0 = rnn_state[0]
        for i in range(rnn_state0.shape[0]):
            y_color = rnn_state_window_var[i]*1000
            cv2.line(rnn_state_img, (i*neuron_interval, int(vanilla_vertical/2)), (i*neuron_interval, int(vanilla_vertical/2) + int(rnn_state0[i]*90)), (0,y_color,255), 4)

        # visualize y1 on rnn_state_img as bar chart
        y10 = y1[0]
        for i in range(y10.shape[0]):
            cv2.line(rnn_state_img, (i*neuron_interval + output_horizontal, output_vertical), (i*neuron_interval + output_horizontal, output_vertical + int(y10[i]*30)), (0,255,0), 4)

        leaf_3_mean = jnp.mean(leaf_3, axis=1)
        rnn_state0_contrib = jnp.multiply(leaf_3_mean, rnn_state0)
        for i in range(rnn_state0_contrib.shape[0]):
            cv2.line(rnn_state_img, (i*neuron_interval, contribution_height), (i*neuron_interval, contribution_height + int(rnn_state0_contrib[i]*90)), (0,200,0), 4)
            
        cv2.imshow("rnn_state_img", rnn_state_img)
        k = cv2.waitKey(1)

    # draw Energy_trace as a line chart
    plt.figure()
    plt.plot(Energy_trace)
    plt.xlabel("time step")
    plt.ylabel("Energy")
    plt.title("Energy trace")
    plt.show()

    # # save rnn_state to a json file
    # pth = "./logs/state.json"
    # with open(pth, "w") as f:
    #     json.dump({"data": rnn_state[0].tolist()}, f)


if __name__ == "__main__":
    main()
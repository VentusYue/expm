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
    redundancy = 5
    diverse_set_capacity = 5
    collection_capacity = 20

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
    parser.add_argument("--seq_len", type=int, default=8)
    parser.add_argument("--redundancy", type=int, default=3)
    parser.add_argument("--diverse_set_capacity", type=int, default=5)
    parser.add_argument("--collection_capacity", type=int, default=20)
    parser.add_argument('--cropped_l', type=int, default=6)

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
    redundancy = args.redundancy
    seq_len = args.seq_len
    diverse_set_capacity = args.diverse_set_capacity
    cropped_l = args.cropped_l

    print("redun: ", redundancy)
    print("seq_len", seq_len)
    print("cropped_l", cropped_l)

    nn_type = ''
    if rpl_config.nn_type == "vanilla":
        nn_type = "vanilla"
    elif rpl_config.nn_type == "gru":
        nn_type = "gru"

    file_name = "obs_data_" + nn_type + "_" + str(seq_len) + "_" + str(redundancy) + "_" + str(diverse_set_capacity) + ".npz"
    obs_file = np.load("./data/" + file_name)
    obs_data = obs_file["obs_data"]
    diverse_set_trajectoies = obs_file["diverse_set_trajectoies"]
    diverse_set_actions = obs_file["diverse_set_actions"]

    for i in range(diverse_set_trajectoies.shape[0]):
        diverse_set_trajectoies[i] = diverse_set_trajectoies[i] - diverse_set_trajectoies[i][0]

    print("obs_data.shape: ", obs_data.shape)
    print("diverse_set_trajectoies.shape: ", diverse_set_trajectoies.shape)
    print("diverse_set_actions.shape: ", diverse_set_actions.shape)

    cropped_obs_data = obs_data[:, :, :cropped_l, :]
    cropped_diverse_set_trajectoies = diverse_set_trajectoies[:, :cropped_l, :]
    cropped_diverse_set_actions = diverse_set_actions[:, :cropped_l]

    print("cropped_obs_data.shape: ", cropped_obs_data.shape)
    print("cropped_diverse_set_trajectoies.shape: ", cropped_diverse_set_trajectoies.shape)
    print("cropped_diverse_set_actions.shape: ", cropped_diverse_set_actions.shape)

    # 保存所有数据到 npz
    file_name = "cropped_obs_data_" + nn_type + "_" + str(cropped_l) + "_" + str(redundancy) + "_" + str(diverse_set_capacity) + ".npz"
    np.savez("./logs/" + file_name,
             obs_data=cropped_obs_data, 
             diverse_set_trajectoies=cropped_diverse_set_trajectoies, 
             diverse_set_actions=cropped_diverse_set_actions, 
             )

if __name__ == "__main__":
    main()
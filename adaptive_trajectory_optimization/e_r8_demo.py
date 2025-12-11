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

    pcs_vanilla = np.load("./logs/pcsvanilla.npy")
    pcs_gru = np.load("./logs/pcsgru.npy")
    minimum_index_set_vanilla = np.load("./logs/minimum_index_setvanilla.npy")
    minimum_index_set_gru = np.load("./logs/minimum_index_setgru.npy")

    minimum_index_set_vanilla = minimum_index_set_vanilla.tolist()
    minimum_index_set_gru = minimum_index_set_gru.tolist()

    # 将 pcs_vanilla 和 pcs_gru 拼接起来
    pcs = np.concatenate((pcs_vanilla, pcs_gru), axis=0)
    pcs_linear = pcs.reshape(-1, pcs.shape[-1])

    pca = PCA()
    pca.fit(pcs_linear)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    for i in range(pcs_vanilla.shape[0]):
        pc = pcs_vanilla[i]
        pc_pca = pca.transform(pc)
        # 绘制 pc_pca 的前三维
        if i in minimum_index_set_vanilla:
            ax.scatter(pc_pca[:,0], pc_pca[:,1], pc_pca[:,2], c='g', alpha=1)
        else:
            ax.scatter(pc_pca[:,0], pc_pca[:,1], pc_pca[:,2], c='r', alpha=0.1)

    for i in range(pcs_gru.shape[0]):
        pc = pcs_gru[i]
        pc_pca = pca.transform(pc)
        # 绘制 pc_pca 的前三维
        if i in minimum_index_set_gru:
            ax.scatter(pc_pca[:,0], pc_pca[:,1], pc_pca[:,2], c='b', alpha=1)
        else:
            ax.scatter(pc_pca[:,0], pc_pca[:,1], pc_pca[:,2], c='gray', alpha=0.1)

    plt.show()


if __name__ == "__main__":
    main()
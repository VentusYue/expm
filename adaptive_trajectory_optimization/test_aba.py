import cmd
from grid_env_ideal_obs_repeat_task import *
from grid_agent import *
from checkpoint_utils import *
from maze_factory import *

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import matplotlib as mpl


import json
from replay_config import *
import argparse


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
        # print("state: ", state)
        # print("goal: ", goal)
        # print("landscape: ", landscape)
    return landscape, state, goal

def colorFader(c1,c2,mix=0): #fade (linear interpolate) from color c1 (at mix=0) to c2 (mix=1)
    c1=np.array(mpl.colors.to_rgb(c1))
    c2=np.array(mpl.colors.to_rgb(c2))
    return mpl.colors.to_hex((1-mix)*c1 + mix*c2)

# compute cosine similarity of two vectors
@partial(jax.jit)
def cos_sim(x, y):
    return jnp.dot(x, y) / (jnp.linalg.norm(x) * jnp.linalg.norm(y))

c1='red' #blue
c2='blue' #green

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
    parser.add_argument("--show_trj", type=str, default=rpl_config.video_output)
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
    rpl_config.video_output = args.show_trj
    rpl_config.life_duration = args.life_duration

    cv2.namedWindow("img", 0)

    """ load model
    """
    params = load_weights(rpl_config.model_pth)

    """ load task
    """
    landscape, state, goal = load_task(pth=rpl_config.task_pth)

    """ create agent
    """
    if rpl_config.nn_type == "vanilla":
        model = RNN(hidden_dims = rpl_config.nn_size)
    elif rpl_config.nn_type == "gru":
        model = GRU(hidden_dims = rpl_config.nn_size)

    # check if param fits the agent
    if rpl_config.nn_type == "vanilla":
        assert params["params"]["Dense_0"]["kernel"].shape[0] == model.hidden_dims + 10

    """ create grid env
    """
    start_time = time.time()
    GE = GridEnv(landscapes = [landscape], width = 12, height = 12, num_envs_per_landscape = 1)
    GE.reset()
    print("time taken to create envs: ", time.time() - start_time)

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

    k1 = jax.random.PRNGKey(npr.randint(0, 1000000))
    concat_obs = GE.concat_obs
    rnn_state = model.initial_state(GE.num_envs)

    """
    --------------------------------------------------------------------------------------------------------------
    """

    n_files = len(os.listdir("./data/adaptive_trajectory_optimization/aba/"))
    n_task = n_files//2

    landscapes = []
    initial_states = []
    goals = []

    for i in range(n_task):
        task_a_name = "./data/adaptive_trajectory_optimization/aba/task_" + str(i) + "_a.json"
        task_b_name = "./data/adaptive_trajectory_optimization/aba/task_" + str(i) + "_b.json"

        landscape_a, state_a, goal_a = load_task(pth=task_a_name)
        landscape_b, state_b, goal_b = load_task(pth=task_b_name)

        landscapes.append(landscape_a)
        landscapes.append(landscape_b)
        initial_states.append(state_a)
        initial_states.append(state_b)
        goals.append(goal_a)
        goals.append(goal_b)

    for i in range(n_task):
        # print("task b", i, "landscape: ", landscapes[2*i+1])

        A1_reward = 0
        A2_reward = 0
        B1_reward = 0

        '''perform task A
        '''
        # print("----------------- perform task A -----------------")
        GE.set_landscapes([landscapes[2*i]])
        # set states of GE
        GE.batched_states = GE.batched_states.at[0, 0].set(initial_states[2*i][0])
        GE.batched_states = GE.batched_states.at[0, 1].set(initial_states[2*i][1])
        # set goals of GE
        GE.batched_goals = GE.batched_goals.at[0, 0].set(goals[2*i][0])
        GE.batched_goals = GE.batched_goals.at[0, 1].set(goals[2*i][1])
        GE.init_batched_states, GE.init_batched_goals = jnp.copy(GE.batched_states), jnp.copy(GE.batched_goals)
        GE.batched_goal_reached = batch_compute_goal_reached(GE.batched_states, GE.batched_goals)
        GE.last_batched_goal_reached = jnp.copy(GE.batched_goal_reached)
        GE.concat_obs = get_ideal_obs_vmap(GE.batched_envs, GE.batched_states, GE.batched_goals, GE.last_batched_goal_reached)
        concat_obs = GE.concat_obs
        rnn_state = model.initial_state(GE.num_envs)

        # result holders
        trajectory = []
        step_count = 0
        step_count_t_1 = 0
        render_id = 0
        start_x, start_y = 20 * GE.batched_states[render_id][0]+10, 20 * GE.batched_states[render_id][1]+10

        for t in range(rpl_config.life_duration):

            _, k2 = jax.random.split(k1)
            k1 = k2

            step_count += 1

            rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
            batched_actions = get_action_vmap(y1)
            batched_goal_reached, concat_obs = GE.step(batched_actions)

            # update result holders
            trajectory.append([20 * GE.batched_states[render_id][0]+10, 20 * GE.batched_states[render_id][1]+10])

            if batched_goal_reached[0] == True:

                A1_reward += 1

                img = GE.render(env_id = render_id)
                # draw trajectory on img
                if len(trajectory) > 1:
                    for i_ in range(len(trajectory)-1):
                        cv2.line(img, (int(trajectory[i_][1]), int(trajectory[i_][0])), (int(trajectory[i_+1][1]), int(trajectory[i_+1][0])), (0,130,0), 2)
                cv2.imshow("img", img)
                k = cv2.waitKey(1)
                trajectory.clear()
                trajectory.append([start_x, start_y])
                # if step_count_t_1 != step_count:
                #     print("step_count: ", step_count)

                step_count_t_1 = step_count
                step_count = 0
        
        '''perform task B
        '''
        # print("----------------- perform task B -----------------")
        GE.set_landscapes([landscapes[2*i]])
        # set states of GE
        GE.batched_states = GE.batched_states.at[0, 0].set(initial_states[2*i+1][0])
        GE.batched_states = GE.batched_states.at[0, 1].set(initial_states[2*i+1][1])
        # set goals of GE
        GE.batched_goals = GE.batched_goals.at[0, 0].set(goals[2*i+1][0])
        GE.batched_goals = GE.batched_goals.at[0, 1].set(goals[2*i+1][1])
        GE.init_batched_states, GE.init_batched_goals = jnp.copy(GE.batched_states), jnp.copy(GE.batched_goals)
        GE.batched_goal_reached = batch_compute_goal_reached(GE.batched_states, GE.batched_goals)
        GE.last_batched_goal_reached = jnp.copy(GE.batched_goal_reached)
        GE.concat_obs = get_ideal_obs_vmap(GE.batched_envs, GE.batched_states, GE.batched_goals, GE.last_batched_goal_reached)
        concat_obs = GE.concat_obs
        # rnn_state = model.initial_state(GE.num_envs)

        # result holders
        trajectory = []
        step_count = 0
        step_count_t_1 = 0
        render_id = 0
        start_x, start_y = 20 * GE.batched_states[render_id][0]+10, 20 * GE.batched_states[render_id][1]+10

        for t in range(rpl_config.life_duration):

            _, k2 = jax.random.split(k1)
            k1 = k2

            step_count += 1

            rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
            batched_actions = get_action_vmap(y1)
            batched_goal_reached, concat_obs = GE.step(batched_actions)

            # update result holders
            trajectory.append([20 * GE.batched_states[render_id][0]+10, 20 * GE.batched_states[render_id][1]+10])

            if batched_goal_reached[0] == True:

                B1_reward += 1

                img = GE.render(env_id = render_id)
                # draw trajectory on img
                if len(trajectory) > 1:
                    for i_ in range(len(trajectory)-1):
                        cv2.line(img, (int(trajectory[i_][1]), int(trajectory[i_][0])), (int(trajectory[i_+1][1]), int(trajectory[i_+1][0])), (0,130,0), 2)
                cv2.imshow("img", img)
                k = cv2.waitKey(1)
                trajectory.clear()
                trajectory.append([start_x, start_y])
                # if step_count_t_1 != step_count:
                #     print("step_count: ", step_count)

                step_count_t_1 = step_count
                step_count = 0

        '''perform task A
        '''
        # print("----------------- perform task A 2nd time-----------------")
        GE.set_landscapes([landscapes[2*i]])
        # set states of GE
        GE.batched_states = GE.batched_states.at[0, 0].set(initial_states[2*i][0])
        GE.batched_states = GE.batched_states.at[0, 1].set(initial_states[2*i][1])
        # set goals of GE
        GE.batched_goals = GE.batched_goals.at[0, 0].set(goals[2*i][0])
        GE.batched_goals = GE.batched_goals.at[0, 1].set(goals[2*i][1])
        GE.init_batched_states, GE.init_batched_goals = jnp.copy(GE.batched_states), jnp.copy(GE.batched_goals)
        GE.batched_goal_reached = batch_compute_goal_reached(GE.batched_states, GE.batched_goals)
        GE.last_batched_goal_reached = jnp.copy(GE.batched_goal_reached)
        GE.concat_obs = get_ideal_obs_vmap(GE.batched_envs, GE.batched_states, GE.batched_goals, GE.last_batched_goal_reached)
        concat_obs = GE.concat_obs
        # rnn_state = model.initial_state(GE.num_envs)

        # result holders
        trajectory = []
        step_count = 0
        step_count_t_1 = 0
        render_id = 0
        start_x, start_y = 20 * GE.batched_states[render_id][0]+10, 20 * GE.batched_states[render_id][1]+10

        for t in range(rpl_config.life_duration):

            _, k2 = jax.random.split(k1)
            k1 = k2

            step_count += 1

            rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
            batched_actions = get_action_vmap(y1)
            batched_goal_reached, concat_obs = GE.step(batched_actions)

            # update result holders
            trajectory.append([20 * GE.batched_states[render_id][0]+10, 20 * GE.batched_states[render_id][1]+10])

            if batched_goal_reached[0] == True:

                A2_reward += 1

                img = GE.render(env_id = render_id)
                # draw trajectory on img
                if len(trajectory) > 1:
                    for i_ in range(len(trajectory)-1):
                        cv2.line(img, (int(trajectory[i_][1]), int(trajectory[i_][0])), (int(trajectory[i_+1][1]), int(trajectory[i_+1][0])), (0,130,0), 2)
                cv2.imshow("img", img)
                k = cv2.waitKey(1)
                trajectory.clear()
                trajectory.append([start_x, start_y])
                # if step_count_t_1 != step_count:
                    # print("step_count: ", step_count)

                step_count_t_1 = step_count
                step_count = 0

        print("A1-B1-A2 reward: [", i, ",", A1_reward, ",", B1_reward, ",", A2_reward, "],")


if __name__ == "__main__":
    main()
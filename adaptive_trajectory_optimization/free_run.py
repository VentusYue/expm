from grid_env_ideal_obs_repeat_task_free_run import *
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

    cv2.namedWindow("rnn_state_img", 0)
    # cv2.namedWindow("img", cv2.WINDOW_GUI_NORMAL)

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

    """ create video writer
    """
    if rpl_config.video_output == "True":
        img = GE.render(env_id = render_id)
        # record a video using opencv
        # fourcc = cv2.VideoWriter_fourcc('F','M','P','4')
        fourcc = cv2.VideoWriter_fourcc('f','m','p','4')
        # fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(rpl_config.log_pth + 'output.mp4',fourcc, 10.0, (img.shape[1], img.shape[0]))

    trajectory = []
    rnn_state_waterfall = []
    rnn_state_waterfall1 = []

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

    var_clt_mean_less_than_0_1 = [1, 5, 6, 11, 13, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25, 27, 28, 34, 44, 46, 57, 62, 65, 68, 80, 82, 83, 88, 89, 96, 98, 100, 102, 104, 108, 113, 116, 120, 122]
    rnn_feature_0 =  [0.9999582767486572, -0.9831897020339966, 0.9996467232704163, -0.9994123578071594, -0.999851405620575, -0.9999927878379822, 0.999983549118042, 0.9612636566162109, 0.9998806715011597, 0.9932894706726074, -0.9997431635856628, 0.9999991059303284, 0.9999998807907104, -0.9999634027481079, 0.9999784231185913, 0.9996755123138428, -0.9992828369140625, 0.8952787518501282, -0.9999989867210388, 0.9748570919036865, 0.9935382008552551, -0.9999995827674866, 0.9871329665184021, 0.9740328788757324, -0.9953449368476868, 0.9701042771339417, -0.9991737604141235, -0.9999988675117493, -0.9990499019622803, -0.999997079372406, 0.9949736595153809, 0.9822999238967896, -0.9999629855155945, -0.9999940991401672, -0.9986229538917542, 0.9996981024742126, 0.9999974370002747, 0.9871447682380676, -0.9999998807907104]
    rnn_feature_1 =  [-0.9998412728309631, 0.9671010375022888, -0.9999982714653015, 0.9992090463638306, 0.9994693994522095, 0.9999602437019348, -0.9925903081893921, -0.9984927773475647, -0.9941282868385315, 0.9965940713882446, 0.9773151278495789, -0.9977096915245056, -0.9996675252914429, 0.9999555349349976, -0.9999988675117493, -0.9978929758071899, 0.9999995231628418, -0.9997955560684204, 0.9996235966682434, 0.9973439574241638, -0.9999579787254333, 0.9999728798866272, 0.9823980927467346, -0.9997960329055786, 0.9941484332084656, -0.9999427795410156, 0.9995871186256409, 0.9999239444732666, 0.9942917823791504, 0.9999849796295166, -0.9987909197807312, -0.9999961256980896, 0.9863384366035461, 0.9999999403953552, 0.9593451619148254, -0.9977843165397644, -0.9793924689292908, -0.9543303847312927, 0.9943166375160217]
    rnn_feature_2 =  [0.9999920725822449, -0.9973777532577515, 0.9999567866325378, -0.9910239577293396, -0.9999980926513672, -0.9999908804893494, 0.9994378089904785, 0.9657203555107117, 0.9999774098396301, -0.9924333691596985, -0.9999697804450989, 0.9999998807907104, 0.9999997615814209, -0.9969027638435364, 0.9999698996543884, 0.9999940991401672, -0.999999463558197, 0.9991713166236877, -0.9999998807907104, -0.9957963228225708, 0.9988913536071777, -0.9999998807907104, -0.9945865869522095, 0.9999521970748901, -0.9996950626373291, 0.9985164403915405, -0.998382568359375, -0.9999978542327881, -0.9999244809150696, -0.9996201395988464, 0.999308168888092, 0.9999228715896606, -0.9999930262565613, -0.9999990463256836, -0.9861818552017212, 0.9988118410110474, 0.9999998807907104, 0.9948789477348328, -0.9999997615814209]
    rnn_feature_3 =  [-0.9705339074134827, 0.9958152174949646, -0.9995390772819519, 0.9999624490737915, 0.999870240688324, 0.9999515414237976, -0.9939287304878235, -0.9997881054878235, -0.9936801791191101, -0.977760910987854, 0.9972586035728455, -0.9999999403953552, -0.9999999403953552, 0.9999993443489075, -0.9999997019767761, -0.9981520771980286, 0.994085431098938, -0.9939032793045044, 0.9999999403953552, -0.991743266582489, -0.9992260932922363, 0.9999999403953552, -0.9556638598442078, -0.9771517515182495, 0.9983199238777161, -0.9999507069587708, 0.9929742217063904, 0.9999997615814209, 0.9999983906745911, 0.9997593760490417, -0.9996225833892822, -0.9998718500137329, 0.9999980330467224, 0.9999902844429016, 0.9994619488716125, -0.9978642463684082, -0.9999993443489075, -0.9995915293693542, 0.9999999403953552]

    for _ in range(rpl_config.life_duration):

        step_count += 1

        """ model forward and step the env
        """
        rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
        batched_actions = get_action_vmap(y1)
        batched_goal_reached, concat_obs = GE.step(batched_actions)

        # print(concat_obs)

        rnn_state_waterfall.append(rnn_state[0].tolist())

        # compute the variance of rnn_state_waterfall in a window of 20 steps
        rnn_state_window = rnn_state_waterfall[-20:]
        rnn_state_window_var = np.var(rnn_state_window, axis=0)

        # print("rnn_state_window_var: ", rnn_state_window_var)
        # print("")

        static_feature = rnn_state[0, var_clt_mean_less_than_0_1]
        sim_to_feature0 = np.dot(static_feature, rnn_feature_0)
        sim_to_feature1 = np.dot(static_feature, rnn_feature_1)
        sim_to_feature2 = np.dot(static_feature, rnn_feature_2)
        sim_to_feature3 = np.dot(static_feature, rnn_feature_3)
        # print("sim_to_features: ", sim_to_feature0, sim_to_feature1, sim_to_feature2, sim_to_feature3)

        quadrant_beleived = np.argmax([sim_to_feature0, sim_to_feature1, sim_to_feature2, sim_to_feature3])
        max_sim = np.max([sim_to_feature0, sim_to_feature1, sim_to_feature2, sim_to_feature3])
        sim_th = -920

        """ render the env
        """
        if rpl_config.visualization == "True" or rpl_config.video_output == "True":
            
            """ visualize concat_obs, rnn_state, y1
            """
            rnn_state_img = rnn_state_img0.copy()
            # visualize rnn_state on rnn_state_img as bar chart
            rnn_state0 = rnn_state[0]
            x_offset = 450
            for i in range(rnn_state0.shape[0]):
                y_color = rnn_state_window_var[i]*1000
                cv2.line(rnn_state_img, (i*neuron_interval, int(vanilla_vertical/2)), (i*neuron_interval, int(vanilla_vertical/2) + int(rnn_state0[i]*90)), (0,y_color,255), 4, cv2.LINE_AA)
            # put text "rnn_state" on the right side of rnn_state0
            cv2.putText(rnn_state_img, "rnn state", (rnn_state0.shape[0]*neuron_interval + 30, int(vanilla_vertical/2)+90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2, cv2.LINE_AA)
            # visualize static_feature on rnn_state_img as bar chart
            for i in range(static_feature.shape[0]):
                y_color = rnn_state_window_var[i]*1000  # TODO: change to static_feature_window_var
                cv2.line(rnn_state_img, (i*neuron_interval+x_offset, int(contribution_height)), (i*neuron_interval+x_offset, int(contribution_height) + int(static_feature[i]*90)), (0,y_color,255), 4, cv2.LINE_AA)
            # draw a rectangle around static_feature
            cv2.rectangle(rnn_state_img, (0*neuron_interval+x_offset, int(contribution_height)-90), (static_feature.shape[0]*neuron_interval+x_offset, int(contribution_height)+90), (100,100,100), 2)
            # put text "static_feature" on the right side of static_feature
            cv2.putText(rnn_state_img, "static feature", (rnn_state0.shape[0]*neuron_interval + 30, int(contribution_height)+90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2, cv2.LINE_AA)
            # draw line from rnn_state0[var_clt_mean_less_than_0_1] to static_feature
            for i in range(len(var_clt_mean_less_than_0_1)):
                start_x = var_clt_mean_less_than_0_1[i]*neuron_interval
                start_y = int(vanilla_vertical/2)+90
                end_x = i*neuron_interval + x_offset
                end_y = int(contribution_height)-90
                cv2.line(rnn_state_img, (start_x, start_y), (end_x, end_y), (0,0,255), 1, cv2.LINE_AA)
            features_interval = 330
            # visualize rnn_feature_0 on rnn_state_img as bar chart
            x_offset = 30
            for i in range(len(rnn_feature_0)):
                y_color = rnn_state_window_var[i]*1000
                feature_height = int(contribution_height) + 300
                cv2.line(rnn_state_img, (i*neuron_interval1+x_offset, feature_height), (i*neuron_interval1+x_offset, feature_height + int(rnn_feature_0[i]*60)), (0,200,0), 2, cv2.LINE_AA)
            # draw a rectangle around rnn_feature_0
            cv2.rectangle(rnn_state_img, (0*neuron_interval1+x_offset, feature_height-60), (len(rnn_feature_0)*neuron_interval1+x_offset, feature_height+60), (100,100,100), 2)
            # put text "right bottom" under the rectangle
            cv2.putText(rnn_state_img, "right bottom", (x_offset, feature_height+100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)
            # visualize rnn_feature_1 on rnn_state_img as bar chart
            x_offset += features_interval
            for i in range(len(rnn_feature_1)):
                y_color = rnn_state_window_var[i]*1000
                feature_height = int(contribution_height) + 300
                cv2.line(rnn_state_img, (i*neuron_interval1+x_offset, feature_height), (i*neuron_interval1+x_offset, feature_height + int(rnn_feature_1[i]*60)), (0,200,0), 2, cv2.LINE_AA)
            # draw a rectangle around rnn_feature_1
            cv2.rectangle(rnn_state_img, (0*neuron_interval1+x_offset, feature_height-60), (len(rnn_feature_1)*neuron_interval1+x_offset, feature_height+60), (100,100,100), 2)
            # put text "left bottom" under the rectangle
            cv2.putText(rnn_state_img, "left bottom", (x_offset, feature_height+100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)
            # visualize rnn_feature_2 on rnn_state_img as bar chart
            x_offset += features_interval
            for i in range(len(rnn_feature_2)):
                y_color = rnn_state_window_var[i]*1000
                feature_height = int(contribution_height) + 300
                cv2.line(rnn_state_img, (i*neuron_interval1+x_offset, feature_height), (i*neuron_interval1+x_offset, feature_height + int(rnn_feature_2[i]*60)), (0,200,0), 2, cv2.LINE_AA)
            # draw a rectangle around rnn_feature_2
            cv2.rectangle(rnn_state_img, (0*neuron_interval1+x_offset, feature_height-60), (len(rnn_feature_2)*neuron_interval1+x_offset, feature_height+60), (100,100,100), 2)
            # put text "right top" under the rectangle
            cv2.putText(rnn_state_img, "right top", (x_offset, feature_height+100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)
            # visualize rnn_feature_3 on rnn_state_img as bar chart
            x_offset += features_interval
            for i in range(len(rnn_feature_3)):
                y_color = rnn_state_window_var[i]*1000
                feature_height = int(contribution_height) + 300
                cv2.line(rnn_state_img, (i*neuron_interval1+x_offset, feature_height), (i*neuron_interval1+x_offset, feature_height + int(rnn_feature_3[i]*60)), (0,200,0), 2, cv2.LINE_AA)
            # draw a rectangle around rnn_feature_3
            cv2.rectangle(rnn_state_img, (0*neuron_interval1+x_offset, feature_height-60), (len(rnn_feature_3)*neuron_interval1+x_offset, feature_height+60), (100,100,100), 2)
            # put text "left top" under the rectangle
            cv2.putText(rnn_state_img, "left top", (x_offset, feature_height+100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)
            # put text "feature template" on the right side of the rectangle
            cv2.putText(rnn_state_img, "feature template", (rnn_state0.shape[0]*neuron_interval + 30, feature_height+30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2, cv2.LINE_AA)

            if max_sim > sim_th:
                if quadrant_beleived == 0:
                    # link the static_feature to the rnn_feature_0
                    cv2.line(rnn_state_img, (static_feature.shape[0]*neuron_interval//2+450, int(contribution_height)+90), (len(rnn_feature_0)*neuron_interval1//2+30, feature_height-60), (0,255,0), 3, cv2.LINE_AA)
                elif quadrant_beleived == 1:
                    # link the static_feature to the rnn_feature_1
                    cv2.line(rnn_state_img, (static_feature.shape[0]*neuron_interval//2+450, int(contribution_height)+90), (len(rnn_feature_1)*neuron_interval1//2+30+features_interval, feature_height-60), (0,255,0), 3, cv2.LINE_AA)
                elif quadrant_beleived == 2:
                    # link the static_feature to the rnn_feature_2
                    cv2.line(rnn_state_img, (static_feature.shape[0]*neuron_interval//2+450, int(contribution_height)+90), (len(rnn_feature_2)*neuron_interval1//2+30+features_interval*2, feature_height-60), (0,255,0), 3, cv2.LINE_AA)
                elif quadrant_beleived == 3:
                    # link the static_feature to the rnn_feature_3
                    cv2.line(rnn_state_img, (static_feature.shape[0]*neuron_interval//2+450, int(contribution_height)+90), (len(rnn_feature_3)*neuron_interval1//2+30+features_interval*3, feature_height-60), (0,255,0), 3, cv2.LINE_AA)

        """ scene display
        """
        if rpl_config.visualization == "True":

            # scale img to match the height of rnn_state_img, and concatenate them horizontally
            cv2.imshow("rnn_state_img", rnn_state_img)

            if step_by_step:
                k = cv2.waitKey(0)
            else:
                k = cv2.waitKey(1)
            if k == ord('r'): 
                quadrant_trj = []
                rnn_state_waterfall.clear()
                rnn_state = model.initial_state(GE.num_envs)
                GE.rnd_goal_collection = get_rnd_goal_collection_vmap(GE.env_keys, GE.batched_envs, GE.width, GE.height, GE.num_free_spaces)
                GE.reset()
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
                    
                trajectory.clear()
            elif k == ord('q'):
                break
            elif k == ord('t'):
                step_by_step = not step_by_step

    # reset Env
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

    rnn_state = model.initial_state(GE.num_envs)
    # add a small perturbation to the rnn_state
    rnn_state = rnn_state.at[0,0].set(0.01)

    # run 2nd time to get the new trajectory
    for _ in range(rpl_config.life_duration):

        step_count += 1

        """ model forward and step the env
        """
        rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)
        batched_actions = get_action_vmap(y1)
        batched_goal_reached, concat_obs = GE.step(batched_actions)

        # print(concat_obs)

        rnn_state_waterfall1.append(rnn_state[0].tolist())

        # compute the variance of rnn_state_waterfall in a window of 20 steps
        rnn_state_window = rnn_state_waterfall1[-20:]
        rnn_state_window_var = np.var(rnn_state_window, axis=0)

        # print("rnn_state_window_var: ", rnn_state_window_var)
        # print("")

        static_feature = rnn_state[0, var_clt_mean_less_than_0_1]
        sim_to_feature0 = np.dot(static_feature, rnn_feature_0)
        sim_to_feature1 = np.dot(static_feature, rnn_feature_1)
        sim_to_feature2 = np.dot(static_feature, rnn_feature_2)
        sim_to_feature3 = np.dot(static_feature, rnn_feature_3)
        # print("sim_to_features: ", sim_to_feature0, sim_to_feature1, sim_to_feature2, sim_to_feature3)

        quadrant_beleived = np.argmax([sim_to_feature0, sim_to_feature1, sim_to_feature2, sim_to_feature3])
        max_sim = np.max([sim_to_feature0, sim_to_feature1, sim_to_feature2, sim_to_feature3])
        sim_th = -920

        """ render the env
        """
        if rpl_config.visualization == "True" or rpl_config.video_output == "True":
            
            """ visualize concat_obs, rnn_state, y1
            """
            rnn_state_img = rnn_state_img0.copy()
            # visualize rnn_state on rnn_state_img as bar chart
            rnn_state0 = rnn_state[0]
            x_offset = 450
            for i in range(rnn_state0.shape[0]):
                y_color = rnn_state_window_var[i]*1000
                cv2.line(rnn_state_img, (i*neuron_interval, int(vanilla_vertical/2)), (i*neuron_interval, int(vanilla_vertical/2) + int(rnn_state0[i]*90)), (0,y_color,255), 4, cv2.LINE_AA)
            # put text "rnn_state" on the right side of rnn_state0
            cv2.putText(rnn_state_img, "rnn state", (rnn_state0.shape[0]*neuron_interval + 30, int(vanilla_vertical/2)+90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2, cv2.LINE_AA)
            # visualize static_feature on rnn_state_img as bar chart
            for i in range(static_feature.shape[0]):
                y_color = rnn_state_window_var[i]*1000  # TODO: change to static_feature_window_var
                cv2.line(rnn_state_img, (i*neuron_interval+x_offset, int(contribution_height)), (i*neuron_interval+x_offset, int(contribution_height) + int(static_feature[i]*90)), (0,y_color,255), 4, cv2.LINE_AA)
            # draw a rectangle around static_feature
            cv2.rectangle(rnn_state_img, (0*neuron_interval+x_offset, int(contribution_height)-90), (static_feature.shape[0]*neuron_interval+x_offset, int(contribution_height)+90), (100,100,100), 2)
            # put text "static_feature" on the right side of static_feature
            cv2.putText(rnn_state_img, "static feature", (rnn_state0.shape[0]*neuron_interval + 30, int(contribution_height)+90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2, cv2.LINE_AA)
            # draw line from rnn_state0[var_clt_mean_less_than_0_1] to static_feature
            for i in range(len(var_clt_mean_less_than_0_1)):
                start_x = var_clt_mean_less_than_0_1[i]*neuron_interval
                start_y = int(vanilla_vertical/2)+90
                end_x = i*neuron_interval + x_offset
                end_y = int(contribution_height)-90
                cv2.line(rnn_state_img, (start_x, start_y), (end_x, end_y), (0,0,255), 1, cv2.LINE_AA)
            features_interval = 330
            # visualize rnn_feature_0 on rnn_state_img as bar chart
            x_offset = 30
            for i in range(len(rnn_feature_0)):
                y_color = rnn_state_window_var[i]*1000
                feature_height = int(contribution_height) + 300
                cv2.line(rnn_state_img, (i*neuron_interval1+x_offset, feature_height), (i*neuron_interval1+x_offset, feature_height + int(rnn_feature_0[i]*60)), (0,200,0), 2, cv2.LINE_AA)
            # draw a rectangle around rnn_feature_0
            cv2.rectangle(rnn_state_img, (0*neuron_interval1+x_offset, feature_height-60), (len(rnn_feature_0)*neuron_interval1+x_offset, feature_height+60), (100,100,100), 2)
            # put text "right bottom" under the rectangle
            cv2.putText(rnn_state_img, "right bottom", (x_offset, feature_height+100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)
            # visualize rnn_feature_1 on rnn_state_img as bar chart
            x_offset += features_interval
            for i in range(len(rnn_feature_1)):
                y_color = rnn_state_window_var[i]*1000
                feature_height = int(contribution_height) + 300
                cv2.line(rnn_state_img, (i*neuron_interval1+x_offset, feature_height), (i*neuron_interval1+x_offset, feature_height + int(rnn_feature_1[i]*60)), (0,200,0), 2, cv2.LINE_AA)
            # draw a rectangle around rnn_feature_1
            cv2.rectangle(rnn_state_img, (0*neuron_interval1+x_offset, feature_height-60), (len(rnn_feature_1)*neuron_interval1+x_offset, feature_height+60), (100,100,100), 2)
            # put text "left bottom" under the rectangle
            cv2.putText(rnn_state_img, "left bottom", (x_offset, feature_height+100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)
            # visualize rnn_feature_2 on rnn_state_img as bar chart
            x_offset += features_interval
            for i in range(len(rnn_feature_2)):
                y_color = rnn_state_window_var[i]*1000
                feature_height = int(contribution_height) + 300
                cv2.line(rnn_state_img, (i*neuron_interval1+x_offset, feature_height), (i*neuron_interval1+x_offset, feature_height + int(rnn_feature_2[i]*60)), (0,200,0), 2, cv2.LINE_AA)
            # draw a rectangle around rnn_feature_2
            cv2.rectangle(rnn_state_img, (0*neuron_interval1+x_offset, feature_height-60), (len(rnn_feature_2)*neuron_interval1+x_offset, feature_height+60), (100,100,100), 2)
            # put text "right top" under the rectangle
            cv2.putText(rnn_state_img, "right top", (x_offset, feature_height+100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)
            # visualize rnn_feature_3 on rnn_state_img as bar chart
            x_offset += features_interval
            for i in range(len(rnn_feature_3)):
                y_color = rnn_state_window_var[i]*1000
                feature_height = int(contribution_height) + 300
                cv2.line(rnn_state_img, (i*neuron_interval1+x_offset, feature_height), (i*neuron_interval1+x_offset, feature_height + int(rnn_feature_3[i]*60)), (0,200,0), 2, cv2.LINE_AA)
            # draw a rectangle around rnn_feature_3
            cv2.rectangle(rnn_state_img, (0*neuron_interval1+x_offset, feature_height-60), (len(rnn_feature_3)*neuron_interval1+x_offset, feature_height+60), (100,100,100), 2)
            # put text "left top" under the rectangle
            cv2.putText(rnn_state_img, "left top", (x_offset, feature_height+100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)
            # put text "feature template" on the right side of the rectangle
            cv2.putText(rnn_state_img, "feature template", (rnn_state0.shape[0]*neuron_interval + 30, feature_height+30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2, cv2.LINE_AA)

            if max_sim > sim_th:
                if quadrant_beleived == 0:
                    # link the static_feature to the rnn_feature_0
                    cv2.line(rnn_state_img, (static_feature.shape[0]*neuron_interval//2+450, int(contribution_height)+90), (len(rnn_feature_0)*neuron_interval1//2+30, feature_height-60), (0,255,0), 3, cv2.LINE_AA)
                elif quadrant_beleived == 1:
                    # link the static_feature to the rnn_feature_1
                    cv2.line(rnn_state_img, (static_feature.shape[0]*neuron_interval//2+450, int(contribution_height)+90), (len(rnn_feature_1)*neuron_interval1//2+30+features_interval, feature_height-60), (0,255,0), 3, cv2.LINE_AA)
                elif quadrant_beleived == 2:
                    # link the static_feature to the rnn_feature_2
                    cv2.line(rnn_state_img, (static_feature.shape[0]*neuron_interval//2+450, int(contribution_height)+90), (len(rnn_feature_2)*neuron_interval1//2+30+features_interval*2, feature_height-60), (0,255,0), 3, cv2.LINE_AA)
                elif quadrant_beleived == 3:
                    # link the static_feature to the rnn_feature_3
                    cv2.line(rnn_state_img, (static_feature.shape[0]*neuron_interval//2+450, int(contribution_height)+90), (len(rnn_feature_3)*neuron_interval1//2+30+features_interval*3, feature_height-60), (0,255,0), 3, cv2.LINE_AA)

        """ scene display
        """
        if rpl_config.visualization == "True":

            # scale img to match the height of rnn_state_img, and concatenate them horizontally
            cv2.imshow("rnn_state_img", rnn_state_img)

            if step_by_step:
                k = cv2.waitKey(0)
            else:
                k = cv2.waitKey(1)
            if k == ord('r'): 
                quadrant_trj = []
                rnn_state_waterfall1.clear()
                rnn_state = model.initial_state(GE.num_envs)
                GE.rnd_goal_collection = get_rnd_goal_collection_vmap(GE.env_keys, GE.batched_envs, GE.width, GE.height, GE.num_free_spaces)
                GE.reset()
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
                    
                trajectory.clear()
            elif k == ord('q'):
                break
            elif k == ord('t'):
                step_by_step = not step_by_step


    # do PCA on rnn_state_waterfall
    def colorFader(c1,c2,mix=0): #fade (linear interpolate) from color c1 (at mix=0) to c2 (mix=1)
        c1=np.array(mpl.colors.to_rgb(c1))
        c2=np.array(mpl.colors.to_rgb(c2))
        return mpl.colors.to_hex((1-mix)*c1 + mix*c2)
    c1='red' #blue
    c2='blue' #green

    pca = PCA()  
    pca.fit(np.array(rnn_state_waterfall))

    xt = pca.transform(np.array(rnn_state_waterfall))
    xt1 = pca.transform(np.array(rnn_state_waterfall1))

    k1 = 0
    k2 = 1
    k3 = 2

    fig = plt.figure()
    ax = plt.axes(projection='3d')
    line, = ax.plot([], [], [], 'ro', markersize=10)
    # set line color
    line.set_color('red')
    line.set_markevery([])
    line1, = ax.plot([], [], [], 'ro', markersize=10)
    # set line color
    line1.set_color('green')
    line1.set_markevery([])
    n = len(rnn_state_waterfall)-1
    for i in range(0,n):
        ax.plot([xt[i, k1], xt[i+1, k1]], [xt[i, k2], xt[i+1, k2]], [xt[i, k3], xt[i+1, k3]], color=colorFader(c1,c2,i/n), linewidth = 1)
        ax.plot([xt1[i, k1], xt1[i+1, k1]], [xt1[i, k2], xt1[i+1, k2]], [xt1[i, k3], xt1[i+1, k3]], color=colorFader(c1,c2,i/n), linewidth = 1)
    # 动画更新函数 
    def animate(i): 
        line.set_data(xt[i:i+1, k1], xt[i:i+1, k2])
        line.set_3d_properties(xt[i:i+1, k3])
        line.set_markevery([0])

        line1.set_data(xt1[i:i+1, k1], xt1[i:i+1, k2])
        line1.set_3d_properties(xt1[i:i+1, k3])
        line1.set_markevery([0])
        return line,

    print("xt.shape[0]: ", xt.shape[0])
    ani = animation.FuncAnimation(fig, animate, frames=xt.shape[0], interval=10, blit=False)

    plt.show()
            
if __name__ == "__main__":
    main()
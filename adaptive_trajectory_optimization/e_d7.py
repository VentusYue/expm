import os
from traceback import print_tb
from jax import grad
import jax.numpy as jnp
from jax import jit
import time
import matplotlib
import numpy as np
import numpy.random as npr
import jax
import jax.numpy as jnp
from jax import device_put
from jax import jit, grad, lax, random
from jax.example_libraries import optimizers
from jax.example_libraries import stax
from jax.example_libraries.stax import Dense, FanOut, Relu, Softplus, Sigmoid, FanInSum
from jax.nn import sigmoid
from functools import partial
from jax import vmap
from flax import linen as nn
from flax.training import train_state
from flax import struct
from jax import lax

from jax import tree_util
from jax.tree_util import tree_structure
from jax.tree_util import tree_flatten, tree_unflatten

import jax.experimental.sparse as sparse

import optax
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.integrate import odeint

from matplotlib.animation import FuncAnimation


def spring_damper_ode(state, t, k, b, m):
    """
    一维阻尼弹簧振子系统的微分方程
    """
    x, v = state
    dxdt = v
    dvdt = -(k/m)*x - (b/m)*v
    return [dxdt, dvdt]

def plot_phase_space(k, b, m, x_range=(-1, 1), v_range=(-1, 1), density=20):
    """
    绘制一维阻尼弹簧振子系统的二维相空间的向量场
    """
    x = np.linspace(x_range[0], x_range[1], density)
    v = np.linspace(v_range[0], v_range[1], density)
    X, V = np.meshgrid(x, v)
    DXDT, DVDT = spring_damper_ode([X, V], 0, k, b, m)
    print("DXDT.shape: ", DXDT.shape)
    print("DVDT.shape: ", DVDT.shape)
    M = np.hypot(DXDT, DVDT)
    M[M == 0] = 1
    DXDT /= M
    DVDT /= M
    plt.quiver(X, V, DXDT, DVDT, M, pivot='mid')
    plt.xlabel('x')
    plt.ylabel('v')
    plt.title('Phase Space')

def plot_trajectory(k, b, m, x0, v0, t_max=500.0, dt=0.01):
    """
    绘制一维阻尼弹簧振子系统的相空间轨迹
    """
    t = np.arange(0, t_max, dt)
    y0 = [x0, v0]
    y = np.zeros((len(t), len(y0)))
    y[0, :] = y0
    v_increase_step = 20  # 每隔v_increase_step步增加一次速度
    v_increase = 0.7  # 增加的速度值

    v_input_i = 0
    v_input_seq = [0.7,0.1,-0.3,0.2,-0.5,0.9]
    def v_input_func():
        nonlocal v_input_i
        v_input_i += 1
        if v_input_i % len(v_input_seq) == 0:
            v_input_i = 0
        return v_input_seq[v_input_i % len(v_input_seq)]

    for i in range(1, len(t)):
        tspan = [t[i-1], t[i]]
        y[i, :] = odeint(spring_damper_ode, y[i-1,:], tspan, args=(k, b, m))[-1,:]
        if i >= 700 and i % v_increase_step == 0:
            # y[i, 1] += v_increase
            y[i, 1] += v_input_func()
            
    alpha = np.linspace(0.1, 1, len(t))
    for i in range(1, len(t)):
        if i > 1:
            plt.plot(y[i-1:i+1, 0], y[i-1:i+1, 1], 'b-', alpha=alpha[i])

    # plt.plot(y[:, 0], y[:, 1], 'b-')

    plt.plot(y0[0], y0[1], 'r.', markersize=10)
    plt.xlabel('x')
    plt.ylabel('v')
    plt.title('Phase Space Trajectory')
    plt.xlim([-2, 2])
    plt.ylim([-1, 1])

def main():
    # 绘制一维阻尼弹簧振子系统的二维相空间的向量场
    k = 1.0  # 弹簧刚度系数
    b = 0.2  # 阻尼系数
    m = 1.0  # 质量
    plot_phase_space(k, b, m, x_range=(-2, 2), v_range=(-2, 2), density=20)

    # 绘制一维阻尼弹簧振子系统的相空间轨迹
    # x0 = 1.0  # 初始位置
    # v0 = 0.0  # 初始速度
    x0 = np.random.uniform(-1.0, 1.0)  # 初始位置
    v0 = np.random.uniform(-1.0, 1.0)  # 初始速度
    plot_trajectory(k, b, m, x0, v0)

    plt.show()

if __name__ == '__main__':
    main()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from pathlib import Path
from datetime import datetime

# ==========================================
# 1. 环境定义 (Environment) - 物理场升级
# ==========================================
class Environment:
    def __init__(self, width=20, height=20):
        self.width = width
        self.height = height

        # --- 气味源参数 (基于菲克定律的理想稳态) ---
        self.source_pos = np.array([18.0, 18.0])
        self.R_max = 26  # 气味场的最大有效半径
        self.epsilon = 0.1  # 源头物理半径 (防止除零)

        # --- 光源参数 (基于高斯分布的聚光灯) ---
        self.light_pos = np.array([10.0, 10.0])  # 设定在路径关键点
        self.I_0 = 1.0  # 中心最大光强
        self.sigma_light = 1.5  # 光斑标准差 (2*sigma 为视觉边界)

    def get_smell_concentration(self, x, y):
        """
        [修改点 1] 对数分布气味场
        C(r) = ln(R_max / r) / ln(R_max / epsilon)
        """
        dist = np.sqrt((x - self.source_pos[0]) ** 2 + (y - self.source_pos[1]) ** 2)

        # 物理截断
        if dist >= self.R_max:
            return 0.0
        if dist < self.epsilon:
            return 1.0

        # 归一化对数计算
        # 分母用于将浓度归一化到 0~1 之间
        val = np.log(self.R_max / dist)
        max_val = np.log(self.R_max / self.epsilon)
        return val / max_val

    def get_light_intensity(self, x, y):
        """
        [修改点 2] 高斯分布光场
        I(r) = I_0 * exp(-r^2 / 2sigma^2)
        """
        dist = np.sqrt((x - self.light_pos[0]) ** 2 + (y - self.light_pos[1]) ** 2)
        # 高斯衰减
        intensity = self.I_0 * np.exp(-(dist ** 2) / (2 * self.sigma_light ** 2))
        return intensity


# ==========================================
# 2. 神经形态小鼠定义 (NeuroMouse Agent)
# ==========================================
class NeuroMouse:
    def __init__(self, start_x, start_y):
        # --- 物理状态 ---
        self.x = start_x
        self.y = start_y
        self.theta = np.pi / 4  # 初始朝向 (90度)
        self.sensor_dist = 1 # 传感器距离
        self.sensor_angle = np.pi / 4
        self.did_move = False
        self.move_type = None

        # --- 运动参数 ---
        self.step_size = 1.0  # 步长
        self.turn_angle = np.pi / 8
        self.path_length = 0
        self.exploration_path_length = 0

        # --- 仿真时间参数 ---
        self.time_window = 100
        self.dt = 0.001  # s

        # --- 神经网络参数 ---
        # A. 突触权重 (初始值)
        self.w_L_to_LT = 0.1
        self.w_R_to_RT = 0.1
        self.w_H = 1.0
        self.w_L = 0.01
        # 用于记录每个 dt 的历史
        self.W_L = []
        self.W_R = []
        self.v_LT_list = []
        self.v_RT_list = []
        # 用于记录每个step的结束时刻
        self.step_end_indices = []

        # B. 电导弛豫系数
        self.tau_trace_R = 0.05
        self.tau_trace_L = 0.05
        self.tau_max = 0.1
        self.tau_min = 0.01

        # C. 后级神经元 (LIF)
        self.v_LT = 0.0
        self.v_RT = 0.0
        self.v_th = 4.0
        self.leak = 0.05
        self.inhibit_k = 0.01

        # 学习参数
        self.lr = 0.4

        # [新增] 韦伯定律参数
        self.weber_sensitivity = 50.0
        self.max_rate = 800  # 最大发放频率（Hz）
        self.poisson_spike_L = []
        self.poisson_spike_R = []

        # --- 探索策略参数 ---
        self.rng = np.random.default_rng(325)

        # 后级神经元无激活时的随机探索角度
        # 建议 45°~90°，初始可取 60°
        self.explore_turn_std = np.pi / 8

        # 探索时不建议走完整步长，避免错误方向越走越远
        self.explore_step_ratio = 0.5

        # 记录探索次数，便于后续统计和绘图
        # self.explore_count = 0

        # self.rng = np.random.default_rng(seed)

    def get_sensor_pos(self):
        """计算左右虚拟传感器的坐标"""
        sl_x = self.x + self.sensor_dist * np.cos(self.theta + self.sensor_angle)
        sl_y = self.y + self.sensor_dist * np.sin(self.theta + self.sensor_angle)
        sr_x = self.x + self.sensor_dist * np.cos(self.theta - self.sensor_angle)
        sr_y = self.y + self.sensor_dist * np.sin(self.theta - self.sensor_angle)
        return (sl_x, sl_y), (sr_x, sr_y)

    def generate_poisson_train(self, concentration):
        """
        [修改点 3] 韦伯定律编码 + 泊松生成
        """
        k = self.max_rate / np.log(1.0 + 1.0 * self.weber_sensitivity)
        Rate = k * np.log(1.0 + concentration * self.weber_sensitivity)
        Prob = Rate * self.dt

        # 为了仿真效果暂且随机 (也可在外部固定 seed)
        seed = 99
        np.random.seed(seed)
        train = (np.random.rand(self.time_window) < Prob).astype(int)
        # train = (self.rng.random(self.time_window) < Prob).astype(int)
        return train

    def step(self, env):
        # 1. --- 感知 (Sensing) ---
        (sl_x, sl_y), (sr_x, sr_y) = self.get_sensor_pos()
        conc_L = env.get_smell_concentration(sl_x, sl_y)
        conc_R = env.get_smell_concentration(sr_x, sr_y)

        # 编码 (Encoding)
        train_L = self.generate_poisson_train(conc_L)
        train_R = self.generate_poisson_train(conc_R)

        # 危险阈值
        danger_threshold = np.exp(-2)

        # 光强
        light_L = env.get_light_intensity(sl_x, sl_y)
        light_R = env.get_light_intensity(sr_x, sr_y)

        for t in range(self.time_window):
            spike_L = train_L[t]
            spike_R = train_R[t]

            self.poisson_spike_L.append(spike_L)
            self.poisson_spike_R.append(spike_R)

            # 2. --- 突触及权重动态 ---

            # 记录每一个 dt 的突触权重值
            self.W_L.append(self.w_L_to_LT)
            self.W_R.append(self.w_R_to_RT)

            # 权重更新 (LTD or Forgetting)
            k_tau = (self.tau_max - self.tau_min) /danger_threshold
            if light_L < danger_threshold:
                self.tau_trace_L = self.tau_max - k_tau * light_L
                # self.w_L_to_LT = self.w_L_to_LT * np.exp(-1 / (self.time_window * self.tau_trace_L))
                self.w_L_to_LT = self.w_L_to_LT * np.exp(-1 / (1/self.dt * self.tau_trace_L))
            else:
                self.w_L_to_LT -= self.lr

            if light_R < danger_threshold:
                self.tau_trace_R = self.tau_max - k_tau * light_R
                # self.w_R_to_RT = self.w_R_to_RT * np.exp(-1 / (self.time_window * self.tau_trace_R))
                self.w_R_to_RT = self.w_R_to_RT * np.exp(-1 / (1/self.dt * self.tau_trace_R))
            else:
                self.w_R_to_RT -= self.lr

            self.w_L_to_LT = np.clip(self.w_L_to_LT, self.w_L, self.w_H)
            self.w_R_to_RT = np.clip(self.w_R_to_RT, self.w_L, self.w_H)

            # 产生突触电流
            i_LT = self.w_L_to_LT * spike_L
            i_RT = self.w_R_to_RT * spike_R

            # 3. --- 神经元积分与侧向抑制 ---
            inh_L = self.inhibit_k * self.v_RT
            inh_R = self.inhibit_k * self.v_LT

            self.v_LT = self.v_LT * (1 - self.leak) + i_LT - inh_L
            self.v_RT = self.v_RT * (1 - self.leak) + i_RT - inh_R

            # 设置后级神经元积分电压下限
            self.v_LT = max(self.v_LT, 0.0)
            self.v_RT = max(self.v_RT, 0.0)

            # 记录后级神经元积分
            self.v_LT_list.append(self.v_LT)
            self.v_RT_list.append(self.v_RT)

            # 4. --- 决策与动作 ---
            fire_LT = self.v_LT >= self.v_th
            fire_RT = self.v_RT >= self.v_th

            self.did_move = False

            if fire_LT and fire_RT:
                self.x += self.step_size * np.cos(self.theta)
                self.y += self.step_size * np.sin(self.theta)
                self.path_length += self.step_size
                self.v_LT, self.v_RT = 0, 0
                self.did_move = True
                self.move_type = 'Straight'
                self.step_end_indices.append(len(self.W_L) - 1)
                break
            elif fire_LT:
                self.theta += self.turn_angle
                self.x += self.step_size * np.cos(self.theta) * 0.5
                self.y += self.step_size * np.sin(self.theta) * 0.5
                self.path_length += self.step_size * 0.5
                self.v_LT, self.v_RT = 0, 0
                self.did_move = True
                self.move_type = 'Left'
                self.step_end_indices.append(len(self.W_L) - 1)
                break
            elif fire_RT:
                self.theta -= self.turn_angle
                self.x += self.step_size * np.cos(self.theta) * 0.5
                self.y += self.step_size * np.sin(self.theta) * 0.5
                self.path_length += self.step_size * 0.5
                self.v_LT, self.v_RT = 0, 0
                self.did_move = True
                self.move_type = 'Right'
                self.step_end_indices.append(len(self.W_L) - 1)
                break
            elif t == self.time_window - 1:
                # 超时强制移动
                # self.x += self.step_size * np.cos(self.theta)
                # self.y += self.step_size * np.sin(self.theta)
                # self.v_LT, self.v_RT = 0, 0
                # self.did_move = True
                # self.move_type = 'Confused'
                # self.step_end_indices.append(len(self.W_L) - 1)
                # fire_LT = True
                # fire_RT = True

                # 后级神经元 LT / RT 均未达到阈值：
                # 不再强制直行，而是触发低速随机角度探索

                dtheta = self.rng.normal(0.0, self.explore_turn_std)
                self.theta += dtheta

                self.x += self.explore_step_ratio * self.step_size * np.cos(self.theta)
                self.y += self.explore_step_ratio * self.step_size * np.sin(self.theta)

                self.path_length += self.step_size * self.explore_step_ratio
                self.exploration_path_length += self.step_size * self.explore_step_ratio

                self.v_LT, self.v_RT = 0, 0
                self.did_move = True
                self.move_type = 'Explore'

                self.step_end_indices.append(len(self.W_L) - 1)

                # 注意：探索不是由 LT/RT 发放触发的
                fire_LT = False
                fire_RT = False

                break

        self.x = np.clip(self.x, 0, env.width)
        self.y = np.clip(self.y, 0, env.height)

        # 5. --- 在线学习 (R-STDP) ---

        if self.did_move :
            (new_sl_x, new_sl_y), (new_sr_x, new_sr_y) = self.get_sensor_pos()
            new_conc_L = env.get_smell_concentration(new_sl_x, new_sl_y)
            new_conc_R = env.get_smell_concentration(new_sr_x, new_sr_y)
            new_light_L = env.get_light_intensity(new_sl_x, new_sl_y)
            new_light_R = env.get_light_intensity(new_sr_x, new_sr_y)

            reward_L = True if (new_conc_L - conc_L) >= 0 else False
            reward_R = True if (new_conc_R - conc_R) >= 0 else False

            phi_L = True if new_light_L < danger_threshold else False
            phi_R = True if new_light_R < danger_threshold else False

            if fire_LT:
                if reward_L:
                    if phi_L:
                        self.w_L_to_LT += self.lr
                    else:
                        self.w_L_to_LT -= self.lr
                if reward_R:
                    if phi_R:
                        self.w_R_to_RT += self.lr * 0.5
                    else:
                        self.w_R_to_RT -= self.lr * 0.5
            if fire_RT:
                if reward_R:
                    if phi_R:
                        self.w_R_to_RT += self.lr
                    else:
                        self.w_R_to_RT -= self.lr
                if reward_L:
                    if phi_L:
                        self.w_L_to_LT += self.lr * 0.5
                    else:
                        self.w_L_to_LT -= self.lr * 0.5

            if self.move_type == 'Explore':
                if reward_L:
                    if phi_L:
                        self.w_L_to_LT += 1.5 * self.lr
                    else:
                        self.w_L_to_LT -= 1.5 * self.lr
                if reward_R:
                    if phi_R:
                        self.w_R_to_RT += 1.5 * self.lr
                    else:
                        self.w_R_to_RT -= 1.5 * self.lr

            self.w_L_to_LT = np.clip(self.w_L_to_LT, self.w_L, self.w_H)
            self.w_R_to_RT = np.clip(self.w_R_to_RT, self.w_L, self.w_H)

        return self.x, self.y, new_sl_x, new_sl_y, new_sr_x, new_sr_y, self.did_move, self.move_type


# ==========================================
# 3. 主仿真循环与可视化
# ==========================================
def compute_firing_rate(spike_train, dt, window_ms=1000):
    window_size = max(1, int(window_ms / 1000 / dt))
    if window_size % 2 == 0:
        window_size += 1   # 改成奇数窗，中心更明确

    spike_train = np.asarray(spike_train, dtype=float)
    firing_rate = np.full(len(spike_train), np.nan)

    half_window = window_size // 2

    for i in range(half_window, len(spike_train) - half_window):
        window = spike_train[i - half_window : i + half_window + 1]
        firing_rate[i] = np.sum(window) / (window_size * dt)

    return firing_rate

def run_simulation():
    env = Environment()
    start_x, start_y = 2.0, 2.0
    mouse = NeuroMouse(start_x, start_y)
    (start_sl_x, start_sl_y), (start_sr_x, start_sr_y) = mouse.get_sensor_pos()
    end_flag = False

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path("data/test").mkdir(parents=True, exist_ok=True)

    steps = 100
    path_x = []
    path_y = []
    # [新增] 记录左右传感器的历史位置
    path_sl_x, path_sl_y = [], []
    path_sr_x, path_sr_y = [], []

    sl_c, sl_l = [], []
    sr_c, sr_l = [], []

    path_x.append(start_x)
    path_y.append(start_y)
    path_sl_x.append(start_sl_x)
    path_sl_y.append(start_sl_y)
    path_sr_x.append(start_sr_x)
    path_sr_y.append(start_sr_y)

    sl_c.append(env.get_smell_concentration(start_sl_x, start_sl_y))
    sr_c.append(env.get_smell_concentration(start_sr_x, start_sr_y))
    sl_l.append(env.get_light_intensity(start_sl_x, start_sl_y))
    sr_l.append(env.get_light_intensity(start_sr_x, start_sr_y))

    print("Simulating NeuroMouse...")
    for t in range(steps):
        px, py, psl_x, psl_y, psr_x, psr_y ,pm, mty = mouse.step(env)
        print(f"at step {t}: P({px:.1f}, {py:.1f}), M({mty}), W_l({mouse.w_L_to_LT:.2f}), W_r({mouse.w_R_to_RT:.2f})")
        path_x.append(px)
        path_y.append(py)
        path_sl_x.append(psl_x)
        path_sl_y.append(psl_y)
        path_sr_x.append(psr_x)
        path_sr_y.append(psr_y)

        sl_c.append(env.get_smell_concentration(psl_x, psl_y))
        sr_c.append(env.get_smell_concentration(psr_x, psr_y))
        sl_l.append(env.get_light_intensity(psl_x, psl_y))
        sr_l.append(env.get_light_intensity(psr_x, psr_y))

        # 到达判定
        dist_to_target = np.sqrt((px - env.source_pos[0]) ** 2 + (py - env.source_pos[1]) ** 2)
        if dist_to_target < 1.0:
            print(f"Target reached at step {t}! Path Length = {mouse.path_length:.2f}, Exploration Length = {mouse.exploration_path_length:.2f}")
            end_flag = True
            break

    weight_data = np.column_stack((mouse.W_L, mouse.W_R))
    v_data = np.column_stack((mouse.v_LT_list, mouse.v_RT_list))
    path_data = np.column_stack((path_x, path_y, path_sl_x, path_sl_y, path_sr_x, path_sr_y))
    spike_data = np.column_stack((mouse.poisson_spike_L, mouse.poisson_spike_R))
    step_data = np.column_stack(mouse.step_end_indices)
    odor_light = np.column_stack((sl_c, sr_c, sl_l, sr_l))

    # total_moves = len(path_x) - 1
    # explore_ratio = mouse.explore_count / total_moves if total_moves > 0 else 0

    # print(f"Total moves: {total_moves}")
    # print(f"Explore moves: {mouse.explore_count}")
    # print(f"Explore ratio: {explore_ratio:.2%}")

    # 保存数据 (这里保存了全部历史，数据量较大)
    # 也可以选择只保存每一步的快照以减小体积
    np.savetxt(f"data/test_1/V2_weight_{run_id}.csv", weight_data, delimiter=",")
    np.savetxt(f"data/test_1/V2_v_{run_id}.csv", v_data, delimiter=",")
    np.savetxt(f"data/test_1/V2_path_{run_id}.csv", path_data, delimiter=",")
    np.savetxt(f"data/test_1/V2_spike_{run_id}.csv", spike_data, delimiter=",")
    np.savetxt(f"data/test_1/V2_step_{run_id}.csv", step_data, delimiter=",")
    np.savetxt(f"data/test_1/V2_odor_light_{run_id}.csv", odor_light, delimiter=",")

    # --- 绘图 (修改为上下布局) ---
    # fig, ax1 = plt.subplots(1, 1, figsize=(8, 8))
    # fig, (ax2, ax3) = plt.subplots(2, 1, figsize=(15, 8))
    # fig, (ax4, ax5) = plt.subplots(2, 1, figsize=(15, 8))
    fig = plt.figure(figsize=(18, 12), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, width_ratios=[1.15, 1.0])

    ax1 = fig.add_subplot(gs[:, 0])  # 左侧整列：轨迹图
    ax2 = fig.add_subplot(gs[0, 1])  # 右上1：权重
    ax3 = fig.add_subplot(gs[1, 1])  # 右上2：膜电位
    ax4 = fig.add_subplot(gs[2, 1])  # 右下1：左脉冲
    ax5 = fig.add_subplot(gs[3, 1])  # 右下2：右脉冲

    # === 图1: 轨迹与环境 ===
    x_grid = np.linspace(0, env.width, 200)
    y_grid = np.linspace(0, env.height, 200)
    X, Y = np.meshgrid(x_grid, y_grid)

    dist_map = np.sqrt((X - env.source_pos[0]) ** 2 + (Y - env.source_pos[1]) ** 2)
    safe_dist = np.maximum(dist_map, env.epsilon)
    Z_smell = np.log(env.R_max / safe_dist) / np.log(env.R_max / env.epsilon)
    Z_smell = np.clip(Z_smell, 0, 1.0)
    Z_smell[dist_map > env.R_max] = 0.0

    contour = ax1.contourf(X, Y, Z_smell, levels=50, cmap='viridis', alpha=0.8)

    if env.I_0 > 0.0:
        dist_light_map = np.sqrt((X - env.light_pos[0]) ** 2 + (Y - env.light_pos[1]) ** 2)
        Z_light = env.I_0 * np.exp(-(dist_light_map ** 2) / (2 * env.sigma_light ** 2))
        colors_light = [(1, 0, 0, 0), (1, 0, 0, 0.6)]
        cmap_light = mcolors.LinearSegmentedColormap.from_list('LightRed', colors_light)
        ax1.contourf(X, Y, Z_light, levels=np.linspace(0.0, 1.0, 50), cmap=cmap_light)

        visual_radius = 2 * env.sigma_light
        light_circle = plt.Circle(env.light_pos, visual_radius, color='red', fill=False, linestyle='--', linewidth=2,
                                label=r'Danger Zone (2$\sigma$)')
        ax1.add_patch(light_circle)
        ax1.scatter([env.light_pos[0]], [env.light_pos[1]], color='red', marker='X', s=100, label='Light Center',
                    zorder=10)

    ax1.plot(path_x, path_y, color='white', linewidth=2, linestyle='-', label='Trajectory')

    for i in range(len(path_x)):
        # 获取该时刻的坐标
        cx, cy = path_x[i], path_y[i]
        lx, ly = path_sl_x[i], path_sl_y[i]
        rx, ry = path_sr_x[i], path_sr_y[i]

        # 绘制连接线 (Center -> Left, Center -> Right)
        # 颜色设为浅灰色，透明度 0.5，模拟触须或身体支架
        ax1.plot([cx, lx], [cy, ly], color='lightgray', linewidth=1.0, alpha=0.6)
        ax1.plot([cx, rx], [cy, ry], color='lightgray', linewidth=1.0, alpha=0.6)

        # 绘制传感器点
        # Left=Cyan (青色), Right=Magenta (洋红)
        # s=5 设置点的大小，alpha=0.6 设置透明度
        ax1.scatter(lx, ly, s=8, c='cyan', alpha=0.6, marker='o', zorder=5)
        ax1.scatter(rx, ry, s=8, c='orange', alpha=0.6, marker='o', zorder=5)
        ax1.text(path_x[i], path_y[i], str(i), fontsize=6, color='black',
                 bbox=dict(facecolor='white', alpha=0.1, edgecolor='none', pad=0.8),
                 zorder=20)

    ax1.scatter([start_x], [start_y], color='blue', s=100, edgecolors='white', linewidth=2, label='Start', zorder=10)
    ax1.scatter([env.source_pos[0]], [env.source_pos[1]], color='gold', marker='*', s=300, edgecolors='black', label='Cheese', zorder=10)

    cbar_ticks = np.arange(0, 1.1, 0.1)
    cbar = ax1.figure.colorbar(contour, ax=ax1, fraction=0.046, pad=0.04, ticks=cbar_ticks)
    cbar.set_label('Odor Concentration (Log Scale)', rotation=270, labelpad=15)

    ax1.set_title("NeuroMouse Trajectory with Log-Odor & Gaussian-Light")
    ax1.set_xlim(0, env.width)
    ax1.set_ylim(0, env.height)
    ax1.legend(loc='upper left')
    ax1.set_aspect('equal')

    # === 图2: 突触权重变化 (每个 dt) ===
    for step_num, idx in enumerate(mouse.step_end_indices, start=1):
        # y_val = max(mouse.W_L[idx], mouse.W_R[idx])
        ax2.axvline(idx, color='gray', linestyle=':', linewidth=1.0, alpha=0.5)
        ax2.text(idx, mouse.w_H + 0.08, str(step_num),
                 fontsize=3.5, ha='center', va='bottom', color='black',
                 bbox=dict(facecolor='white', alpha=0.1, edgecolor='none', pad=0.5))
    # 直接使用 mouse.W_L 和 mouse.W_R，这两个列表记录了所有 dt 的值
    ax2.plot(mouse.W_L, label='Left Synapse', color='cyan', linewidth=1)
    ax2.plot(mouse.W_R, label='Right Synapse', color='orange', linewidth=1)

    ax2.axhline(mouse.w_H, color='red', linestyle='--', linewidth=1.5)
    ax2.axhline(mouse.w_L, color='blue', linestyle='--', linewidth=1.5)

    ax2.text(0.05, mouse.w_H, 'Max', color='red',
             transform=ax2.get_yaxis_transform(),
             ha='right', va='top', fontsize=10)

    ax2.text(0.05, mouse.w_L, 'Min', color='blue',
             transform=ax2.get_yaxis_transform(),
             ha='right', va='bottom', fontsize=10)

    ax2.legend(loc='upper right', fontsize=10, framealpha=0.75,
               borderpad=0.3, handlelength=1.8)

    # === 图3: 后级神经元积分 (每个 dt) ===
    for step_num, idx in enumerate(mouse.step_end_indices, start=1):
        # y_val = max(mouse.v_LT_list[idx], mouse.v_RT_list[idx])
        ax3.axvline(idx, color='gray', linestyle=':', linewidth=1.0, alpha=0.5)
        ax3.text(idx, mouse.v_th + 1.0, str(step_num),
                 fontsize=3.5, ha='center', va='bottom', color='black',
                 bbox=dict(facecolor='white', alpha=0.1, edgecolor='none', pad=0.5))
    # 直接使用 mouse.v_LT_list 和 mouse.v_RT_list，这两个列表记录了所有 dt 的值
    ax3.plot(mouse.v_LT_list, label='Left Turn Neuron', color='cyan', linewidth=0.5)
    ax3.plot(mouse.v_RT_list, label='Right Turn Neuron', color='orange', linewidth=0.5)

    ax3.axhline(mouse.v_th, color='red', linestyle='--', linewidth=1.5)

    ax3.text(-0.01, mouse.v_th, 'Threshold', color='red',
             transform=ax3.get_yaxis_transform(),
             ha='right', va='center', fontsize=10)

    ax3.legend(loc='upper right', fontsize=10, framealpha=0.75,
               borderpad=0.3, handlelength=1.8)

    # === 图4&5: 泊松神经元发放脉冲 (每个 dt) ===
    # === 图4: 左侧脉冲 + 发放率 ===
    rate_L = compute_firing_rate(mouse.poisson_spike_L, mouse.dt, window_ms=50)

    ax4.step(range(len(mouse.poisson_spike_L)), mouse.poisson_spike_L, where='mid',
             color='cyan', linewidth=0.1, alpha=0.8)
    ax4.set_title("Left Poisson Neuron Spike + Firing Rate")
    ax4.set_xlabel("Time (dt)")
    ax4.set_ylabel("Spike")
    ax4.set_ylim(-0.05, 1.05)
    ax4.grid(True, linestyle='--')

    ax4_r = ax4.twinx()
    ax4_r.plot(rate_L, color='grey', linewidth=1, alpha=0.9)
    ax4_r.set_ylabel("Firing Rate (Hz)")
    # rate_L_max = np.nanmax(rate_L) if np.any(np.isfinite(rate_L)) else 1.0
    ax4_r.set_ylim(0, mouse.max_rate+50)

    # === 图5: 右侧脉冲 + 发放率 ===
    rate_R = compute_firing_rate(mouse.poisson_spike_R, mouse.dt, window_ms=50)

    ax5.step(range(len(mouse.poisson_spike_R)), mouse.poisson_spike_R, where='mid',
             color='orange', linewidth=0.1, alpha=0.8)
    ax5.set_title("Right Poisson Neuron Spike + Firing Rate")
    ax5.set_xlabel("Time (dt)")
    ax5.set_ylabel("Spike")
    ax5.set_ylim(-0.05, 1.05)
    ax5.grid(True, linestyle='--')

    ax5_r = ax5.twinx()
    ax5_r.plot(rate_R, color='grey', linewidth=1, alpha=0.9)
    ax5_r.set_ylabel("Firing Rate (Hz)")
    # rate_R_max = np.nanmax(rate_R) if np.any(np.isfinite(rate_R)) else 1.0
    ax5_r.set_ylim(0, mouse.max_rate+50)

    # plt.tight_layout()
    plt.savefig(f"data/test_1/V2_result_{run_id}.png", dpi=400, bbox_inches="tight")
    plt.savefig(f"data/test_1/V2_result_{run_id}.pdf", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    run_simulation()
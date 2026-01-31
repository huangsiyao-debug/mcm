import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================= 1. 参数初始化 =================
LAT = 20.0  # 纬度 (来自数据文件)
H_WINDOW = 1.5  # 假设窗户高度为 1.5m
WWR_SOUTH = 0.45  # 南向窗墙比
A_WALL_SOUTH = 60 * 7  # 60m长 * 2层(约7m高)
A_W = A_WALL_SOUTH * WWR_SOUTH  # 南向窗户总面积 (约 189 m^2)
SHGC = 0.6  # 玻璃太阳得热系数 (典型值) [cite: 2]


# ================= 2. 太阳几何函数 =================
def get_solar_angles(day_of_year, hour, lat):
    # 赤纬角 delta
    delta = 23.45 * np.sin(np.radians(360 * (284 + day_of_year) / 365))
    # 时角 omega (简化的太阳时计算)
    omega = 15 * (hour - 12.5)

    phi = np.radians(lat)
    delta_rad = np.radians(delta)
    omega_rad = np.radians(omega)

    # 太阳高度角 alpha
    sin_alpha = np.sin(phi) * np.sin(delta_rad) + np.cos(phi) * np.cos(delta_rad) * np.cos(omega_rad)
    alpha = np.degrees(np.arcsin(np.clip(sin_alpha, -1, 1)))

    # 太阳方位角 As (南向为 180)
    cos_as = (np.sin(delta_rad) - np.sin(np.radians(alpha)) * np.sin(phi)) / (np.cos(np.radians(alpha)) * np.cos(phi))
    as_angle = np.degrees(np.arccos(np.clip(cos_as, -1, 1)))
    if hour > 12: as_angle = 360 - as_angle

    return max(0, alpha), as_angle


# ================= 3. 数据处理与模拟 =================
# 加载数据
file_path = r'D:\其他\POWER_Point_Hourly_20200101_20221231_020d00N_080d00E_LST.csv'
df = pd.read_csv(file_path, skiprows=10)

# 定义夏季学期 (例如 5月到 9月)
summer_df = df[(df['MO'] >= 5) & (df['MO'] <= 9)].copy()

d_range = np.arange(0, 2.1, 0.1)  # 遮阳深度 D 从 0 到 2 米
total_heat_results = []

for D in d_range:
    q_total = 0
    for _, row in summer_df.iterrows():
        # 计算该时刻的太阳位置
        n = pd.Timestamp(int(row['YEAR']), int(row['MO']), int(row['DY'])).dayofyear
        alpha, As = get_solar_angles(n, row['HR'], LAT)

        if alpha > 0:
            # 南向入射角 theta_i (南向墙方位角为 180)
            cos_theta_i = np.cos(np.radians(alpha)) * np.cos(np.radians(As - 180))
            if cos_theta_i > 0:
                # 遮阳板阴影垂直长度 L (Profile Angle 投影)
                tan_profile = np.tan(np.radians(alpha)) / np.cos(np.radians(As - 180))
                L = D * tan_profile
                # 遮挡比例 S
                S = np.clip(L / H_WINDOW, 0, 1)

                # 瞬时得热公式: Q = (1-S) * I * Aw * SHGC * cos(theta_i)
                q_in = (1 - S) * row['ALLSKY_SFC_SW_DWN'] * A_W * SHGC * cos_theta_i
                q_total += q_in

    total_heat_results.append(q_total)

# ================= 4. 寻找最优解 =================
optimal_idx = np.argmin(total_heat_results)
optimal_D = d_range[optimal_idx]

print(f"Optimal Shading Depth D*: {optimal_D:.2f} meters")

# 可视化结果
plt.figure(figsize=(10, 6))
plt.plot(d_range, total_heat_results, marker='o', color='b')
plt.axvline(optimal_D, color='r', linestyle='--', label=f'Optimal D={optimal_D}m')
plt.xlabel('Shading Overhang Depth D (m)')
plt.ylabel('Total Summer Heat Gain (W·h)')
plt.title('Optimization of Shading for Sungrove University (Model 1)')
plt.legend()
plt.grid(True)
plt.show()


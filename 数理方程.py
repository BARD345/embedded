import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# 1. 物理与网格参数定义（柱坐标 r-z 系统）
D = 0.4  # 扩散系数 [cm]
Sigma_a = 0.04  # 吸收截面 [cm^-1]
R = 50.0  # 堆芯径向半径 [cm]
H = 100.0  # 堆芯轴向高度 [cm]
Nr = 40  # 径向网格数
Nz = 80  # 轴向网格数
dr = R / (Nr - 1)  # 径向网格宽度 [cm]
dz = H / (Nz - 1)  # 轴向网格宽度 [cm]

# 2. 初始化通量矩阵（未知数）
phi = np.ones((Nr, Nz))  # 初始猜测值
phi_new = np.zeros((Nr, Nz))  # 迭代更新矩阵

# 3. 边界条件函数（柱坐标适配）
def apply_boundary(phi):
    # 轴向边界：z=0（下）和 z=H（上）反射层，导数为0
    phi[:, 0] = phi[:, 1]  # z=0 边界
    phi[:, Nz-1] = phi[:, Nz-2]  # z=H 边界
    
    # 径向边界：r=R 真空边界，r=0 中心对称性
    for j in range(Nz):
        # r=R 边界（i=Nr-1）
        phi[Nr-1, j] = (2 * D) / (2 * D + dr * Sigma_a) * phi[Nr-2, j]
        # r=0 中心（i=0）已通过导数离散处理，此处无需额外操作
    return phi

# 4. 高斯-赛德尔迭代求解
max_iter = 2000  # 最大迭代次数
tolerance = 1e-6  # 收敛判据
converged = False

for iter_num in range(max_iter):
    phi = apply_boundary(phi)  # 先更新边界
    r_vals = np.linspace(0, R, Nr)  # r_i = i*dr

    # 遍历所有节点求解（i：径向，j：轴向）
    for i in range(Nr):
        for j in range(Nz):
            # 中心节点（i=0）：径向导数特殊离散
            if i == 0:
                if j == 0 or j == Nz-1:
                    continue  # 边界已处理
                # 径向二阶导数：4(phi1j - phi0j)/dr²
                d2phi_dr2 = 4 * (phi[i+1, j] - phi[i, j]) / (dr**2)
                # 轴向二阶导数：中心差分
                d2phi_dz2 = (phi[i, j+1] - 2*phi[i, j] + phi[i, j-1]) / (dz**2)
            
            # 径向内部节点（i=1~Nr-2）
            elif 1 <= i <= Nr-2:
                if j == 0 or j == Nz-1:  
                    continue  # 边界已处理
                # 径向二阶导数：有限体积法离散
                r_i = r_vals[i]
                r_ip_half = r_i + 0.5 * dr
                r_im_half = r_i - 0.5 * dr
                term_r = (r_ip_half * phi[i+1, j] - (r_ip_half + r_im_half) * phi[i, j] + r_im_half * phi[i-1, j]) / (r_i * dr**2)
                d2phi_dr2 = term_r
                d2phi_dz2 = (phi[i, j+1] - 2*phi[i, j] + phi[i, j-1]) / (dz**2)
            # 径向边界节点（i=Nr-1）：已通过边界函数处理，跳过
            else:
                continue
            
            # 代入扩散方程求解 phi_new[i,j]
            phi_new[i, j] = D * (d2phi_dr2 + d2phi_dz2) / (2*D*(1/dr**2 + 1/dz**2) + Sigma_a)
    
    # 计算收敛误差（最大绝对差值）
    error = np.max(np.abs(phi_new - phi))
    if error < tolerance:
        print(f"迭代 {iter_num+1} 次收敛，最大误差：{error:.8f}")
        converged = True
        break
    
    # 更新通量矩阵
    phi = phi_new.copy()

if not converged:
    print(f"迭代 {max_iter} 次未达到收敛判据，最大误差：{error:.8f}")

# 5. 结果可视化（r-z 二维通量分布热力图）
r_coords = np.linspace(0, R, Nr)
z_coords = np.linspace(0, H, Nz)
R_grid, Z_grid = np.meshgrid(r_coords, z_coords, indexing='ij')  # 柱坐标网格
plt.rcParams['font.sans-serif'] = ['SimHei']  # SimHei是Windows自带的中文字体
plt.rcParams['axes.unicode_minus'] = False
plt.figure(figsize=(10, 8))
ax = plt.subplot(111)
contour = ax.contourf(R_grid, Z_grid, phi, cmap=cm.jet, levels=50)
plt.colorbar(contour, label='中子通量 [cm^-2 s^-1]', shrink=0.8)
ax.set_xlabel('径向坐标 r [cm]', fontsize=12)
ax.set_ylabel('轴向坐标 z [cm]', fontsize=12)
ax.set_title('二维柱坐标堆芯稳态中子通量分布（扩散理论数值解）', fontsize=14)
ax.set_aspect('equal')  # 保持坐标比例一致
plt.show()

# 可选：绘制径向/轴向通量剖面（验证物理规律）
plt.figure(figsize=(12, 4))
# 轴向剖面（r=0 中心轴）
plt.subplot(121)
plt.plot(z_coords, phi[0, :], 'b-', linewidth=2)
plt.xlabel('轴向坐标 z [cm]')
plt.ylabel('中子通量 [cm^-2 s^-1]')
plt.title('轴向通量剖面（r=0 中心轴）')
plt.grid(True)
# 径向剖面（z=H/2 中间截面）
plt.subplot(122)
plt.plot(r_coords, phi[:, Nz//2], 'r-', linewidth=2)
plt.xlabel('径向坐标 r [cm]')
plt.ylabel('中子通量 [cm^-2 s^-1]')
plt.title('径向通量剖面（z=50 cm 中间截面）')
plt.grid(True)
plt.tight_layout()
plt.show()
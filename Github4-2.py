import numpy as np
import matplotlib.pyplot as plt

# ===== パラメータ =====
lam = 1e-6        # 波長 [m]
k = 2*np.pi/lam
w0 = 0.5e-3         # ビーム径 [m]
theta = np.deg2rad(2)
n = 1.5
beta = k * (n-1) * np.tan(theta)
z = 0.4   # レンズからの距離 [m]

# ===== 空間グリッド =====
N = 512
L = 10e-3
dx = L / N

x = np.linspace(-L/2, L/2, N)
X, Y = np.meshgrid(x, x)
R2 = X**2 + Y**2
R = np.sqrt(R2)

# ===== 入射ガウシアン =====
E = np.exp(-R2 / w0**2)

# ===== レンズ位相 =====
E = E * np.exp(-1j * beta * R)

# ===== フレネル伝搬（FFTベース）=====
# 周波数軸
fx = np.fft.fftfreq(N, d=dx)
fx = np.fft.fftshift(fx)
FX, FY = np.meshgrid(fx, fx)

# 伝搬カーネル
H = np.exp(-1j * np.pi * lam * z * (FX**2 + FY**2))

# FFT → 伝搬 → IFFT
E_f = np.fft.fftshift(np.fft.fft2(E))
E_prop = np.fft.ifft2(np.fft.ifftshift(E_f * H))

# ===== 強度 =====
I = np.abs(E_prop)**2

# ===== 座標（そのままx,yでOK）=====
# 今回は実空間そのままなのでX,Yを使う

# ===== 表示 =====
plt.imshow(I, extent=[x.min(), x.max(), x.min(), x.max()])
plt.xlim(-5e-3, 5e-3)
plt.ylim(-5e-3, 5e-3)
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title(f"z = {z} m")
plt.colorbar()
plt.show()

# ===== 中央断面 =====
center = N // 2
I_x = I[center, :]
plt.plot(x, I_x)
plt.xlabel("x (m)")
plt.ylabel("Intensity")
plt.title("Beam profile")
plt.grid()
plt.show()


import numpy as np

def q4_0(x):                              # x: 32 个浮点权重
    m = x[np.argmax(np.abs(x))]           # 绝对值最大的那个，保留正负号
    d = m / -8                            # 缩放系数
    if d == 0:                            # 整组都是 0
        return np.float16(0), np.full(32, 8, np.uint8)
    q = np.minimum(15, np.floor(x / d + 8.5)).astype(np.uint8)  # 0..15，即 4 bit
    return np.float16(d), q

def restore(d, q):
    return (q.astype(np.float32) - 8) * np.float32(d)

x = np.random.default_rng(0).normal(0, 0.05, 32).astype(np.float32)
d, q = q4_0(x)
y = restore(d, q)
print("缩放系数", d)
print("原始", x[:5].round(4))
print("整数", q[:5])
print("还原", y[:5].round(4))
print("平均误差", np.abs(x - y).mean().round(5), "| 占用 2+16=18 字节，每权重", 18 * 8 / 32, "bit")

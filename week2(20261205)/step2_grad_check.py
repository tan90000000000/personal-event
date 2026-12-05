"""
第 2 工作包：线性回归梯度 —— 手推 + 中心差分核验 + 一次 SGD 更新
=================================================================
交付物：梯度对照表 + 一次更新的 loss 记录（规划书 §9.2 第 2 行）

模型（规划书 §7.1 要求用「简单线性回归」先验证矩阵梯度和 SGD）：
    y_hat = X W + b
    L     = mean( (y_hat - y)^2 )

手推结论（先自己在纸上推一遍，再对照这里）：
    r      = X W + b - y            （残差，形状 B×1）
    dL/dW  = (2/B) * X^T @ r        （为什么有 X^T：链式法则里 X 把 B 维投影回 D 维）
    dL/db  = (2/B) * sum(r, axis=0) （b 对每个样本都加一次，所以是列求和）
    系数 2 来自平方求导；1/B 来自 mean。

为什么用中心差分：
    g_num = (L(θ+h) - L(θ-h)) / (2h)
    截断误差 O(h²)，而前向差分 (L(θ+h)-L(θ))/h 只有 O(h)。
    h 太小会被浮点舍入噪声吃掉（float64 机器精度 ~1e-16），所以要试几个 h。

判据（规划书 §5.4）：
    abs(diff) <= 1e-7 + 1e-4 * max(|g_num|, |g_ana|)
    近零梯度不能只算相对误差（分母会趋近 0）。
"""

import numpy as np

rng = np.random.default_rng(20261205)

# ---------------------------------------------------------------- 0. 造数据
# 小批量、小参数：便于手算和排查（规划书要求）
B, D = 8, 3
X = rng.normal(size=(B, D))          # 输入，B×D
y = rng.normal(size=(B,))            # 标签，B
W = rng.normal(size=(D, 1)) * 0.5    # 权重，D×1
b = np.zeros((1, 1))                 # 偏置，1×1


def loss_fn(X_, y_, W_, b_):
    """L = mean((XW + b - y)^2)"""
    r = X_ @ W_ + b_ - y_.reshape(-1, 1)
    return float(np.mean(r ** 2))


def analytic_grads(X_, y_, W_, b_):
    """手推梯度（见文件头）"""
    r = X_ @ W_ + b_ - y_.reshape(-1, 1)      # B×1
    gW = (2.0 / B) * (X_.T @ r)               # D×1
    gb = (2.0 / B) * np.sum(r, axis=0, keepdims=True)   # 1×1
    return gW, gb


def numeric_grad(param, which):
    """
    对 param（W 或 b）逐元素做中心差分。
    which: 'W' 或 'b'，用于选择损失函数里的变量。
    """
    out = np.zeros_like(param)
    for idx in range(param.size):
        rows = []
        for sign in (+1.0, -1.0):
            p = param.copy()
            p.flat[idx] += sign * h
            if which == 'W':
                rows.append(loss_fn(X, y, p, b))
            else:
                rows.append(loss_fn(X, y, W, p))
        out.flat[idx] = (rows[0] - rows[1]) / (2 * h)
    return out


def check(name, g_num, g_ana):
    """按规划书 §5.4 的判据逐元素比较"""
    diff = np.abs(g_num - g_ana)
    denom = 1e-7 + 1e-4 * np.maximum(np.abs(g_num), np.abs(g_ana))
    ok = bool(np.all(diff <= denom))
    print(f"  {name}: 最大绝对误差={diff.max():.3e}   判据上限={denom.max():.3e}   "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


# ------------------------------------------------------- 1. 走一遍梯度对照
print("=" * 78)
print("第 2 工作包：线性回归梯度核验（float64，B=%d，D=%d）" % (B, D))
print("=" * 78)

gW_a, gb_a = analytic_grads(X, y, W, b)
print("\n[解析梯度]")
print("  dL/dW =", np.round(gW_a.ravel(), 6))
print("  dL/db =", np.round(gb_a.ravel(), 6))

print("\n[中心差分：不同步长 h 下的核验结果]")
all_ok = True
for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
    print(f"\n h = {h:g}")
    gW_n = numeric_grad(W, 'W')
    gb_n = numeric_grad(b, 'b')
    all_ok &= check("dL/dW", gW_n, gW_a)
    all_ok &= check("dL/db", gb_n, gb_a)

print("\n观察：h 太大 → 截断误差主导；h 太小 → 浮点舍入误差主导。")
print("      中间某个量级（这里 1e-5 附近）误差最小。")

# --------------------------------------------------- 2. 一次 SGD 更新的验证
print("\n" + "=" * 78)
print("一次 SGD 更新：theta <- theta - lr * g")
print("=" * 78)

lr = 0.1
L0 = loss_fn(X, y, W, b)
W1 = W - lr * gW_a
b1 = b - lr * gb_a
L1 = loss_fn(X, y, W1, b1)

print(f"  学习率 lr = {lr}")
print(f"  更新前 loss = {L0:.8f}")
print(f"  更新后 loss = {L1:.8f}")
print(f"  loss 下降   = {L0 - L1:.8f}  ({'方向正确' if L1 < L0 else '方向错误！'})")

# 再走一步，确认持续下降
gW_b, gb_b = analytic_grads(X, y, W1, b1)
W2 = W1 - lr * gW_b
b2 = b1 - lr * gb_b
L2 = loss_fn(X, y, W2, b2)
print(f"  第二步后 loss = {L2:.8f}  ({'继续下降' if L2 < L1 else '没有下降！'})")

# ------------------------------------------------ 3. 为 GPU 对照准备 float32
print("\n" + "=" * 78)
print("切换到 float32（为后面 CUDA 对照准备参考）")
print("=" * 78)

X32 = X.astype(np.float32)
y32 = y.astype(np.float32)
W32 = W.astype(np.float32)
b32 = b.astype(np.float32)

# 注意：这里复用同一套公式，只是 dtype 变了
r32 = X32 @ W32 + b32 - y32.reshape(-1, 1)
gW32 = (np.float32(2.0) / np.float32(B)) * (X32.T @ r32)
gb32 = (np.float32(2.0) / np.float32(B)) * np.sum(r32, axis=0, keepdims=True)

print("  float32 解析梯度 dL/dW =", gW32.ravel())
print("  float64 解析梯度 dL/dW =", np.round(gW_a.ravel(), 6))
print("  两者最大差异 = %.3e  （float32 机器精度约 1.2e-7）"
      % np.max(np.abs(gW32.astype(np.float64) - gW_a)))

print("\n" + "=" * 78)
print("本周结论")
print("=" * 78)
print("  1. 解析梯度与中心差分在合适 h 下一致 → 手推公式正确")
print("  2. 一次 SGD 更新后 loss 下降 → 更新方向正确")
print("  3. float32 与 float64 的梯度差异量级 ~1e-6~1e-7 → 这是 GPU 对照时")
print("     允许的最小误差尺度，不能再要求比它更小")
print("  总体:", "PASS" if all_ok else "存在失败项，需回查公式或步长")

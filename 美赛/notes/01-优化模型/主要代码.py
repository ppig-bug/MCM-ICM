import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LB, UB = -5.0, 5.0
BOUNDS = [(LB, UB)] * 3
STARTS = [np.zeros(3), np.ones(3), -np.ones(3), np.full(3, 5.0), np.full(3, -5.0)]


def f1(x):
    return float(-10 * np.exp(-0.2 * np.hypot(x[0], x[1]))
                 - 10 * np.exp(-0.2 * np.hypot(x[1], x[2])))


def f2(x):
    return float(np.sum(np.abs(x) ** 0.8 + 5 * np.sin(x ** 3)))


# 1. 分别求两个目标的最优，得到理想点
def solve(fun, starts=STARTS, cons=None):
    """多起点 SLSQP：从几个初值各解一次，取最好的，避免停在局部最优。"""
    best_x, best_v = None, np.inf
    for s in starts:
        r = minimize(fun, s, method="SLSQP", bounds=BOUNDS, constraints=cons or [])
        if r.fun < best_v:
            best_x, best_v = r.x, r.fun
    return best_x, best_v


x_1, f1_min = solve(f1)

# f2 是三项相加、三个变量互不影响，所以最小值就是 3 份一维最小值
t = np.linspace(LB, UB, 200001)
g = np.abs(t) ** 0.8 + 5 * np.sin(t ** 3)
k = int(np.argmin(g))
x_2 = np.full(3, t[k])
f2_min = 3 * g[k]

print("min f1 = %8.4f   at x = %s" % (f1_min, np.round(x_1, 4)))
print("min f2 = %8.4f   at x = %s" % (f2_min, np.round(x_2, 4)))
print("理想点 = (%.4f, %.4f)，不可行" % (f1_min, f2_min))

#2. 方法一：加权和法，min w*f1 + (1-w)*f2，w 取 41 个等间距的值
M1 = []
for w in np.linspace(0.0, 1.0, 41):
    def obj(x, w=w):
        return w * f1(x) + (1 - w) * f2(x)

    x, _ = solve(obj, starts=STARTS + [x_2])
    M1.append([w, x[0], x[1], x[2], f1(x), f2(x)])
M1 = np.array(M1)

n_dist = len(np.unique(np.round(M1[:, 1:4], 4), axis=0))
print("\n方法一：加权和法")
print("  41 个权重，得到 %d 个不同的解" % n_dist)
print("  f1 范围 [%.4f, %.4f]，f2 范围 [%.4f, %.4f]"
      % (M1[:, 4].min(), M1[:, 4].max(), M1[:, 5].min(), M1[:, 5].max()))

#3. 方法二：ε 约束法，min f1  s.t. f2 <= ε，ε 取 20 个等间距的值
M2 = []
for eps in np.linspace(f2_min, 0.0, 20):
    cons = [{"type": "ineq", "fun": lambda x, e=eps: e - f2(x)}]
    x, _ = solve(f1, starts=[x_2, np.zeros(3)] + STARTS, cons=cons)
    if f2(x) <= eps + 1e-4:
        M2.append([eps, x[0], x[1], x[2], f1(x), f2(x)])
M2 = np.array(M2)

print("\n方法二：ε 约束法")
print("  20 个 ε，得到 %d 个解" % M2.shape[0])
print("  f1 范围 [%.4f, %.4f]，f2 范围 [%.4f, %.4f]"
      % (M2[:, 4].min(), M2[:, 4].max(), M2[:, 5].min(), M2[:, 5].max()))

#4. 画图
def draw(pts, title, fname, color):
    plt.figure(figsize=(6.5, 4.6))
    plt.scatter(pts[:, 0], pts[:, 1], s=45, c=color, edgecolors="white",
                linewidths=0.6, label=title)
    plt.scatter([f1_min], [f2_min], marker="*", s=240, c="orange", label="ideal point")
    plt.xlabel("$f_1(x)$")
    plt.ylabel("$f_2(x)$")
    plt.title(title)
    plt.grid(alpha=0.35)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close()
    print("已保存", fname)


draw(M1[:, 4:6], "Method 1: weighted sum", "fig_m1.png", "tab:blue")
draw(M2[:, 4:6], "Method 2: epsilon-constraint", "fig_m2.png", "tab:red")

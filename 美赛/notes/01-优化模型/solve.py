# -*- coding: utf-8 -*-
"""
solve.py —— 双目标优化问题求解程序
====================================
模型:
    min f1(x) = sum_{i=1}^{2} -10*exp(-0.2*sqrt(x_i^2 + x_{i+1}^2))
    min f2(x) = sum_{i=1}^{3} ( |x_i|^0.8 + 5*sin(x_i^3) )
    s.t. -5 <= x_i <= 5,  i = 1,2,3

方法:
    1) 单目标精确求解  -> 理想点 / 最差点(支付表)
    2) 归一化线性加权和法 + 多起点 + 权重热启动
    3) 未归一化加权和法（对比实验，用来说明归一化的必要性）
    4) epsilon 约束法
    5) NSGA-II (pymoo，若未安装则自动跳过)

运行:
    python solve.py
    python solve.py --no-nsga

输出:
    results.json    全部数值结果
    tables.json     表格数据（build_docx.py 读取）
    tables.md       可直接粘贴到 Word 的 Markdown 表格
    fig_m1.png      方法一（加权和法）的解
    fig_m2.png      方法二（ε 约束法）的解
    fig_g.png       一维分量 g(t) 的曲线
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize, minimize_scalar

# ----------------------------------------------------------------------------
# 0. 基本设置
# ----------------------------------------------------------------------------
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

LB, UB = -5.0, 5.0
BOUNDS = [(LB, UB), (LB, UB), (LB, UB)]
SEED = 2024
N_WEIGHT = 41          # 权重个数
N_RANDOM = 8           # 每个权重的随机起点个数
TOL = 1e-12

START_BASE = [
    np.zeros(3),
    np.array([1.0, 1.0, 1.0]),
    np.array([-1.0, -1.0, -1.0]),
    np.array([5.0, -5.0, 5.0]),
    np.array([-5.0, 5.0, -5.0]),
    np.array([2.5, 2.5, 2.5]),
    np.array([-2.5, 2.5, -2.5]),
]


def vec(x) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(3)


# ----------------------------------------------------------------------------
# 1. 目标函数
# ----------------------------------------------------------------------------
def obj_f1(x) -> float:
    """第一个目标函数。注意 sum 的下标是 i=1,2，用的是 x_i 与 x_{i+1}。"""
    x = vec(x)
    return float(-10.0 * np.exp(-0.2 * np.hypot(x[0], x[1]))
                 - 10.0 * np.exp(-0.2 * np.hypot(x[1], x[2])))


def obj_f2(x) -> float:
    """第二个目标函数。关于三个分量可分离: f2(x) = g(x1)+g(x2)+g(x3)。"""
    x = vec(x)
    return float(np.sum(np.abs(x) ** 0.8 + 5.0 * np.sin(x ** 3)))


def g_comp(t):
    """f2 的一维分量。向量输入返回数组。"""
    t = np.asarray(t, dtype=float)
    return np.abs(t) ** 0.8 + 5.0 * np.sin(t ** 3)


def g_scalar(t) -> float:
    """标量版本，供 minimize_scalar 使用。"""
    t = float(t)
    return abs(t) ** 0.8 + 5.0 * np.sin(t ** 3)


# ----------------------------------------------------------------------------
# 2. 单目标求解
# ----------------------------------------------------------------------------
def solve_min_f1():
    """min f1。全局最优解析可得：x=0 时两项同时取到 -10，故 f1=-20。"""
    best_x, best_f = np.zeros(3), obj_f1(np.zeros(3))
    for x0 in START_BASE:
        try:
            r = minimize(obj_f1, x0, method="SLSQP", bounds=BOUNDS,
                         options={"maxiter": 500, "ftol": 1e-12})
        except Exception:
            continue
        if np.isfinite(r.fun) and r.fun < best_f:
            best_x, best_f = vec(r.x), float(r.fun)
    # 与解析解 x=0 比较，取其优者（f1 在原点不可微，数值解可能停在附近）
    f0 = obj_f1(np.zeros(3))
    if f0 < best_f:
        best_x, best_f = np.zeros(3), f0
    return best_x, float(best_f)


def solve_min_f2():
    """min f2。可分离，全局最优 = 3 * min g(t)，先密网格再一维精修。"""
    grid = np.linspace(LB, UB, 400001)
    vals = g_comp(grid)
    i = int(np.argmin(vals))
    lo = grid[max(i - 1, 0)]
    hi = grid[min(i + 1, grid.size - 1)]
    r = minimize_scalar(g_scalar, bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-13})
    t_star, g_star = float(r.x), float(r.fun)
    x_star = np.array([t_star, t_star, t_star])
    return x_star, float(3.0 * g_star), t_star, g_star


# ----------------------------------------------------------------------------
# 3. 帕累托筛选与评价指标
# ----------------------------------------------------------------------------
def nd_mask(F: np.ndarray) -> np.ndarray:
    """二维最小化问题的非支配筛选（F 已按 f1 升序遍历）。"""
    order = np.lexsort((F[:, 1], F[:, 0]))
    mask = np.zeros(F.shape[0], dtype=bool)
    best = np.inf
    for i in order:
        if F[i, 1] < best - 1e-12:
            mask[i] = True
            best = F[i, 1]
    return mask


def hypervolume(F: np.ndarray, ref) -> float:
    """二维超体积（目标均为最小化，ref 为参考点，须劣于所有点）。"""
    if F.size == 0:
        return 0.0
    P = F[nd_mask(F)]
    P = P[np.argsort(P[:, 0])]
    r1, r2 = float(ref[0]), float(ref[1])
    hv, prev = 0.0, r2
    for f1v, f2v in P:
        width = r1 - f1v
        height = prev - f2v
        if width > 0 and height > 0:
            hv += width * height
        prev = min(prev, f2v)
    return float(hv)


def spacing(F: np.ndarray) -> float:
    """Schott 间距指标，先按各目标量程归一化。"""
    if F.shape[0] < 3:
        return float("nan")
    lo, hi = F.min(axis=0), F.max(axis=0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    Z = (F - lo) / span
    d = np.empty(Z.shape[0])
    for i in range(Z.shape[0]):
        dij = np.hypot(Z[:, 0] - Z[i, 0], Z[:, 1] - Z[i, 1])
        dij[i] = np.inf
        d[i] = dij.min()
    return float(np.sqrt(np.sum((d.mean() - d) ** 2) / (d.size - 1)))


def count_distinct(X: np.ndarray) -> int:
    if X.size == 0:
        return 0
    return int(np.unique(np.round(X, 4), axis=0).shape[0])


# ----------------------------------------------------------------------------
# 4. 加权和法（归一化 / 未归一化）
# ----------------------------------------------------------------------------
def weighted_sum(weights, z1, r1, z2, r2, normalize: bool, extra_starts=None):
    """
    返回 (F, X, W)：F 为 (n,2) 目标值，X 为 (n,3) 决策变量，W 为对应权重。
    normalize=True 时使用 w*(f1-z1)/r1 + (1-w)*(f2-z2)/r2，
    否则使用原始量纲 w*f1 + (1-w)*f2。
    extra_starts 用于把两个单目标最优解也并入初值集合，保证两端点能落到支付表上。
    """
    rng = np.random.default_rng(SEED)
    F_list, X_list, W_list = [], [], []
    n_fail = 0
    x_prev = np.zeros(3)
    extra = [vec(s) for s in (extra_starts or [])]

    for w in weights:
        w = float(w)

        def Fw(x, _w=w):
            if normalize:
                return _w * (obj_f1(x) - z1) / r1 + (1.0 - _w) * (obj_f2(x) - z2) / r2
            return _w * obj_f1(x) + (1.0 - _w) * obj_f2(x)

        starts = [x_prev] + START_BASE + extra + \
                 [rng.uniform(LB, UB, 3) for _ in range(N_RANDOM)]
        best_x, best_f = None, np.inf
        for x0 in starts:
            try:
                r = minimize(Fw, x0, method="SLSQP", bounds=BOUNDS,
                             options={"maxiter": 500, "ftol": 1e-12})
            except Exception:
                continue
            if np.isfinite(r.fun) and r.fun < best_f:
                best_x, best_f = vec(r.x), float(r.fun)
        if best_x is None:
            n_fail += 1
            continue
        x_prev = best_x
        F_list.append([obj_f1(best_x), obj_f2(best_x)])
        X_list.append(best_x)
        W_list.append(w)

    if not F_list:
        return np.empty((0, 2)), np.empty((0, 3)), np.empty(0), n_fail
    return (np.array(F_list), np.array(X_list), np.array(W_list), n_fail)


def constrained_scan(eps_list, x2_star):
    """epsilon 约束法: 对每个 eps，min f1  s.t. f2(x) <= eps。"""
    rng = np.random.default_rng(SEED + 1)
    F_list, X_list, E_list = [], [], []
    n_fail = 0
    for eps in eps_list:
        eps = float(eps)

        def cons(x, _e=eps):
            return _e - obj_f2(x)

        starts = [vec(x2_star), np.zeros(3)] + START_BASE + \
                 [rng.uniform(LB, UB, 3) for _ in range(6)]
        best_x, best_f = None, np.inf
        for x0 in starts:
            try:
                r = minimize(obj_f1, x0, method="SLSQP", bounds=BOUNDS,
                             constraints=[{"type": "ineq", "fun": cons}],
                             options={"maxiter": 500, "ftol": 1e-12})
            except Exception:
                continue
            if (np.isfinite(r.fun) and r.fun < best_f
                    and obj_f2(r.x) <= eps + 1e-4):
                best_x, best_f = vec(r.x), float(r.fun)
        if best_x is None:
            n_fail += 1
            continue
        F_list.append([obj_f1(best_x), obj_f2(best_x)])
        X_list.append(best_x)
        E_list.append(eps)
    if not F_list:
        return np.empty((0, 2)), np.empty((0, 3)), np.empty(0), n_fail
    return np.array(F_list), np.array(X_list), np.array(E_list), n_fail


# ----------------------------------------------------------------------------
# 5. NSGA-II（可选）
# ----------------------------------------------------------------------------
def run_nsga2(pop: int = 100, gen: int = 200):
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize as pymoo_minimize
    except Exception as exc:                                   # pymoo 未安装
        return None, f"pymoo 不可用（{type(exc).__name__}），已跳过 NSGA-II"

    class BiObjProblem(Problem):
        def __init__(self):
            super().__init__(n_var=3, n_obj=2, n_ieq_constr=0,
                             xl=np.array([LB, LB, LB]), xu=np.array([UB, UB, UB]))

        def _evaluate(self, X, out, *args, **kwargs):
            X = np.atleast_2d(np.asarray(X, dtype=float))
            f1v = np.array([obj_f1(x) for x in X])
            f2v = np.array([obj_f2(x) for x in X])
            out["F"] = np.column_stack([f1v, f2v])

    try:
        res = pymoo_minimize(BiObjProblem(), NSGA2(pop_size=pop),
                             ("n_gen", gen), seed=SEED, verbose=False)
        if res is None or res.X is None:
            return None, "NSGA-II 未返回结果"
        X = np.atleast_2d(np.asarray(res.X, dtype=float))
        F = np.atleast_2d(np.asarray(res.F, dtype=float))
        return (F, X), f"NSGA-II 完成：pop={pop}, gen={gen}"
    except Exception as exc:
        return None, f"NSGA-II 运行异常（{type(exc).__name__}: {exc}），已跳过"


# ----------------------------------------------------------------------------
# 6. 绘图
# ----------------------------------------------------------------------------
def as_F(v):
    a = np.asarray(v, dtype=float)
    return a.reshape(-1, 2) if a.size else np.empty((0, 2))


def as_X(v):
    a = np.asarray(v, dtype=float)
    return a.reshape(-1, 3) if a.size else np.empty((0, 3))


def make_figures(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    un = as_F(data["front_unnorm"])
    ep = as_F(data["front_eps"])
    ns = as_F(data["front_nsga"])
    z1, z2 = data["z_ideal"]

    def _ideal(ax):
        ax.scatter([z1], [z2], marker="*", s=260, c="#f59e0b",
                   edgecolors="#7c2d12", linewidths=0.8,
                   label="ideal point $z^*$", zorder=6)
        ax.axvline(z1, ls=":", lw=1.0, c="#f59e0b")
        ax.axhline(z2, ls=":", lw=1.0, c="#f59e0b")
        ax.set_xlabel(r"$f_1(x)$")
        ax.set_ylabel(r"$f_2(x)$")
        ax.margins(0.08)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14),
                  ncol=2, fontsize=9, frameon=False)

    # --- 图 2: 方法一（加权和法）的结果 -------------------------------------
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    if un.shape[0]:
        P = un[nd_mask(un)]
        ax.scatter(P[:, 0], P[:, 1], s=48, marker="o", c="#1d4ed8",
                   edgecolors="white", linewidths=0.8,
                   label="weighted sum (%d pts)" % P.shape[0], zorder=4)
    _ideal(ax)
    ax.set_title("Method 1: weighted sum", fontsize=12)
    fig.tight_layout()
    fig.savefig("fig_m1.png", bbox_inches="tight")
    plt.close(fig)

    # --- 图 3: 方法二（ε 约束法）的结果 -------------------------------------
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    if ns.shape[0]:
        P = ns[nd_mask(ns)]
        ax.scatter(P[:, 0], P[:, 1], s=12, marker=".", c="#16a34a", alpha=0.8,
                   label="NSGA-II (%d pts)" % P.shape[0], zorder=2)
    if ep.shape[0]:
        P = ep[nd_mask(ep)]
        ax.scatter(P[:, 0], P[:, 1], s=64, marker="s", facecolors="none",
                   edgecolors="#dc2626", linewidths=1.2,
                   label=r"$\varepsilon$-constraint (%d pts)" % P.shape[0], zorder=3)
    _ideal(ax)
    ax.set_title(r"Method 2: $\varepsilon$-constraint (+ NSGA-II check)", fontsize=12)
    fig.tight_layout()
    fig.savefig("fig_m2.png", bbox_inches="tight")
    plt.close(fig)

    # --- 图 1: g(t) 的曲线 ---------------------------------------------------
    t = np.linspace(LB, UB, 4000)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(t, g_comp(t), lw=1.2, c="#1d4ed8", label=r"$g(t)=|t|^{0.8}+5\sin(t^3)$")
    ts, gs = data["t_star"], data["g_star"]
    ax.scatter([ts], [gs], s=90, c="#dc2626", zorder=5, label="global min")
    ax.annotate(r"$t^*=%.4f,\ g=%.4f$" % (ts, gs), xy=(ts, gs),
                xytext=(18, -6), textcoords="offset points", fontsize=9.5,
                color="#991b1b")
    ax.axhline(0.0, lw=0.8, c="k", alpha=0.5)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$g(t)$")
    ax.set_title(r"The 1-D component $g(t)$ on $[-5,5]$", fontsize=12)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_g.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 7. 表格
# ----------------------------------------------------------------------------
def r4(v) -> str:
    return "—" if v is None else "%.4f" % float(v)


def build_tables(data):
    x1s, x2s = data["x_f1star"], data["x_f2star"]
    z1, z2 = data["z_ideal"]
    n1, n2 = data["z_nadir"]

    tab1 = {
        "caption": "表 1  单目标最优解、理想点与最差点（支付表）",
        "header": ["求解方式", "x^{*}", "f_{1}(x^{*})", "f_{2}(x^{*})"],
        "rows": [
            ["单独优化 f_{1}", "(%s, %s, %s)" % tuple(r4(v) for v in x1s), r4(z1), r4(data["f2_at_f1star"])],
            ["单独优化 f_{2}", "(%s, %s, %s)" % tuple(r4(v) for v in x2s), r4(data["f1_at_f2star"]), r4(z2)],
            ["理想点 z^{*}", "不可行", r4(z1), r4(z2)],
            ["最差点 z^{nad}", "—", r4(n1), r4(n2)],
        ],
    }

    # 表 2: 方法一（加权和法）在几个权重下的解
    rows = []
    W1 = np.asarray(data.get("w_un", []), dtype=float).ravel()
    X1 = as_X(data.get("x_un", []))
    F1 = as_F(data.get("front_unnorm", []))
    if W1.size:
        for tw in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            i = int(np.argmin(np.abs(W1 - tw)))
            rows.append(["%.1f" % W1[i]]
                        + [r4(v) for v in X1[i]]
                        + [r4(F1[i, 0]), r4(F1[i, 1])])
    tab2 = {
        "caption": "表 2  加权和法在不同权重下解出的 x",
        "header": ["w", "x1", "x2", "x3", "f1", "f2"],
        "rows": rows,
    }

    # 表 3: 方法二（ε 约束法）在几个 ε 下的解
    rows = []
    E1 = np.asarray(data.get("eps_used", []), dtype=float).ravel()
    X2 = as_X(data.get("x_eps", []))
    F2 = as_F(data.get("front_eps", []))
    if E1.size and X2.shape[0] == E1.size:
        idx = np.unique(np.linspace(0, E1.size - 1, min(10, E1.size)).astype(int))
        for i in idx:
            rows.append(["%.3f" % E1[i]]
                        + [r4(v) for v in X2[i]]
                        + [r4(F2[i, 0]), r4(F2[i, 1])])
    tab3 = {
        "caption": "表 3  ε 约束法在不同 ε 下解出的 x",
        "header": ["ε", "x1", "x2", "x3", "f1", "f2"],
        "rows": rows,
    }

    return {"tab1": tab1, "tab2": tab2, "tab3": tab3}


def tables_to_markdown(tables):
    out = []
    for name in ("tab1", "tab2", "tab3"):
        t = tables[name]
        out.append("**%s**\n" % t["caption"])
        out.append("| " + " | ".join(t["header"]) + " |")
        out.append("|" + "|".join(["---"] * len(t["header"])) + "|")
        for row in t["rows"]:
            out.append("| " + " | ".join(str(c) for c in row) + " |")
        out.append("")
    return "\n".join(out)


# ----------------------------------------------------------------------------
# 8. 主流程
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-nsga", action="store_true", help="跳过 NSGA-II")
    ap.add_argument("--no-fig", action="store_true", help="不生成图片")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 70)
    print("双目标优化问题求解")
    print("=" * 70)

    # --- 6.1 单目标最优 ---
    x_f1star, f1_min = solve_min_f1()
    x_f2star, f2_min, t_star, g_star = solve_min_f2()
    f2_at_f1star = obj_f2(x_f1star)
    f1_at_f2star = obj_f1(x_f2star)

    print("\n[单目标最优]")
    print("  min f1: x* = %s,  f1 = %.6f,  f2 = %.6f"
          % (np.round(x_f1star, 6), f1_min, f2_at_f1star))
    print("  min f2: x* = %s,  f1 = %.6f,  f2 = %.6f"
          % (np.round(x_f2star, 6), f1_at_f2star, f2_min))
    print("  g 的全局最小: t* = %.6f, g = %.6f" % (t_star, g_star))

    z1, z2 = float(f1_min), float(f2_min)          # 理想点
    n1, n2 = float(f1_at_f2star), float(f2_at_f1star)  # 最差点（支付表）
    r1 = max(n1 - z1, 1e-9)
    r2 = max(n2 - z2, 1e-9)
    print("  理想点 z* = (%.4f, %.4f)   最差点 z_nad = (%.4f, %.4f)" % (z1, z2, n1, n2))
    print("  归一化量程 r1 = %.4f, r2 = %.4f" % (r1, r2))

    # --- 6.2 方法一：加权和法 ---
    weights = np.linspace(0.0, 1.0, N_WEIGHT)
    print("\n[方法一] 加权和法，权重个数 = %d" % N_WEIGHT)
    F_un, X_un, W_un, fail_un = weighted_sum(weights, z1, r1, z2, r2, False,
                                             extra_starts=[np.zeros(3), x_f2star])
    print("  有效解 %d, 互异解 %d, 失败 %d"
          % (F_un.shape[0], count_distinct(X_un), fail_un))

    # --- 6.3 方法二：epsilon 约束 ---
    eps_list = np.linspace(z2, n2, max(N_WEIGHT // 2, 11))
    F_ep, X_ep, E_ep, fail_ep = constrained_scan(eps_list, x_f2star)
    print("\n[方法二] ε 约束法，ε 个数 = %d" % len(eps_list))
    print("  有效解 %d, 失败 %d" % (F_ep.shape[0], fail_ep))

    # --- 6.4 NSGA-II ---
    nsga_msg = "已跳过"
    F_ns, X_ns = np.empty((0, 2)), np.empty((0, 3))
    if not args.no_nsga:
        out, nsga_msg = run_nsga2()
        if out is not None:
            F_ns, X_ns = out[0], out[1]
        print("  NSGA-II  : %s" % nsga_msg)

    # --- 6.5 统一参考点与指标 ---
    # 取支付表最差点再外扩 0.5 作为公共参考点，保证所有前沿点都严格优于它
    ref = (float(n1) + 0.5, float(n2) + 0.5)

    metrics = {}
    for key, F in (("weighted", F_un), ("eps", F_ep), ("nsga2", F_ns)):
        if F.size == 0:
            continue
        metrics[key] = {
            "n_sol": int(F.shape[0]),
            "n_front": int(nd_mask(F).sum()),
            "hv": hypervolume(F, ref),
            "spacing": spacing(F),
        }
    print("\n[评价指标] 参考点 ref = (%.4f, %.4f)" % ref)
    for k, v in metrics.items():
        print("  %-8s 解数=%3d 前沿=%3d HV=%.4f S=%.4f"
              % (k, v["n_sol"], v["n_front"], v["hv"], v["spacing"]))

    # 把加权和法的互异解按 f1 排序列出来，方便核对它到底落在哪一段
    if F_un.shape[0]:
        uniq = np.unique(np.round(F_un, 4), axis=0)
        uniq = uniq[np.argsort(uniq[:, 0])]
        print("\n[加权和法的互异解 %d 个，按 f1 排序]" % uniq.shape[0])
        for a, b in uniq:
            print("  f1=%9.4f   f2=%9.4f" % (a, b))

    # --- 6.6 折中解（取自 ε 约束法的前沿）---
    compromise = None
    if F_ep.shape[0]:
        src_F, src_X, src_tag = F_ep, X_ep, "ε约束"
    else:
        src_F, src_X, src_tag = F_un, X_un, "加权和"
    if src_F.shape[0]:
        Z = np.column_stack([(src_F[:, 0] - z1) / r1, (src_F[:, 1] - z2) / r2])
        i = int(np.argmin(np.hypot(Z[:, 0], Z[:, 1])))
        compromise = {"x": [float(v) for v in src_X[i]],
                      "f1": float(src_F[i, 0]),
                      "f2": float(src_F[i, 1]),
                      "w": None,
                      "src": src_tag}
        print("\n[折中解] 来源=%s  x=(%s)  f1=%.4f  f2=%.4f"
              % (src_tag,
                 ", ".join("%.4f" % v for v in compromise["x"]),
                 compromise["f1"], compromise["f2"]))

    # --- 6.7 汇总 ---
    data = {
        "x_f1star": [float(v) for v in x_f1star],
        "x_f2star": [float(v) for v in x_f2star],
        "f1_min": float(f1_min),
        "f2_min": float(f2_min),
        "t_star": float(t_star),
        "g_star": float(g_star),
        "f2_at_f1star": float(f2_at_f1star),
        "f1_at_f2star": float(f1_at_f2star),
        "z_ideal": [z1, z2],
        "z_nadir": [n1, n2],
        "r1": r1, "r2": r2,
        "ref": [float(ref[0]), float(ref[1])],
        "front_unnorm": F_un.tolist(),
        "x_un": X_un.tolist(),
        "w_un": W_un.tolist(),
        "front_eps": F_ep.tolist(),
        "x_eps": X_ep.tolist(),
        "eps_used": [float(e) for e in E_ep],
        "front_nsga": F_ns.tolist(),
        "metrics": metrics,
        "compromise": compromise,
        "n_weight": int(N_WEIGHT),
        "nsga_msg": nsga_msg,
        "elapsed": float(time.time() - t0),
    }

    with open("results.json", "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)

    tables = build_tables(data)
    with open("tables.json", "w", encoding="utf-8") as fp:
        json.dump(tables, fp, ensure_ascii=False, indent=2)
    with open("tables.md", "w", encoding="utf-8") as fp:
        fp.write(tables_to_markdown(tables))

    if not args.no_fig:
        print("\n[绘图]")
        try:
            make_figures(data)
            print("  已生成 fig_g.png / fig_m1.png / fig_m2.png")
        except Exception as exc:
            print("  绘图失败: %s: %s" % (type(exc).__name__, exc))

    print("\n[输出] results.json / tables.json / tables.md")
    print("总耗时 %.2f s" % data["elapsed"])


if __name__ == "__main__":
    main()

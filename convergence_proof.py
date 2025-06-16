"""收敛性证明示例代码

本脚本展示如何借助马尔可夫链与 Lyapunov 函数形式化分析
Cooperative Hybrid 算法的收敛性。这里以一个简化的状态转移
模型说明算法最终以概率 1 收敛到帕累托最优集。
"""

import numpy as np


def absorbing_probabilities(P: np.ndarray) -> np.ndarray:
    """计算吸收马尔可夫链最终进入各吸收态的概率。

    参数
    ------
    P: np.ndarray
        转移矩阵，假设后若干状态为吸收态。
    返回
    ------
    np.ndarray
        每个非吸收状态最终到达各吸收态的概率矩阵。
    """
    n = P.shape[0]
    # 假设最后一个状态为吸收态
    num_absorbing = 1
    Q = P[: n - num_absorbing, : n - num_absorbing]
    R = P[: n - num_absorbing, n - num_absorbing :]
    I = np.eye(Q.shape[0])
    N = np.linalg.inv(I - Q)  # 基本矩阵
    B = N @ R                 # 吸收概率
    return B


def lyapunov_expectation(P: np.ndarray, V: np.ndarray) -> np.ndarray:
    """计算一步转移后 Lyapunov 函数的期望值。

    参数
    ------
    P: np.ndarray
        转移矩阵。
    V: np.ndarray
        各状态下的 Lyapunov 函数取值（如 HV 差距）。
    返回
    ------
    np.ndarray
        每个状态下一步的 Lyapunov 期望。
    """
    return P @ V


if __name__ == "__main__":
    # 一个简单的三状态模型：0->探索，1->改进，2->帕累托最优(吸收)
    P = np.array([
        [0.5, 0.4, 0.1],
        [0.3, 0.5, 0.2],
        [0.0, 0.0, 1.0],
    ])

    # 计算收敛到吸收态(帕累托最优)的概率
    B = absorbing_probabilities(P)
    print("各非吸收状态最终到达最优态的概率:\n", B)

    # 定义 Lyapunov 函数：HV 差距
    V = np.array([1.0, 0.5, 0.0])
    next_V = lyapunov_expectation(P, V)
    print("一步转移后的 Lyapunov 期望:", next_V)

    if np.all(next_V <= V + 1e-8):
        print("Lyapunov 函数期望不增，满足收敛条件")
    else:
        print("Lyapunov 函数未满足单调性")


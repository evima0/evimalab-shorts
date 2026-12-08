"""ブラウニーの焦げない切り方: 2 ピースだけが型の縁に触れる 16 ピースの切り方。

使い方:
    python brownie.py            # tile.csv（1 ピースの頂点）と pieces.png（図）を書き出す
    python brownie.py --check    # 加えて、合同・重なり・すき間・縁との距離を確かめる（shapely が必要）

必要なもの: numpy、matplotlib（--check には shapely も）
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

N = 7                               # 2 枚で 2N 枚を囲む（合計 2N + 2 = 16 枚）
ALPHA = math.atan(2 / math.sqrt(3))  # 辺 BC の傾きを決める角。θ が最大（ピースがいちばん太い）になる値
A_FRAC = 0.5                        # 出っぱりの付け根の位置（くちばしの 1 区間の長さに対する割合）
T_FRAC = 0.085                      # 出っぱりの先の位置（同上）
BEVEL = 0.2                         # 角 F・E の面取りの長さ
BEVEL_DEG = 30.0                    # 面取りの向き


def rot(p, center, ang):
    """点 p を center のまわりに ang（反時計回りが正）だけ回す。"""
    p, center = np.asarray(p, dtype=float), np.asarray(center, dtype=float)
    c, s = math.cos(ang), math.sin(ang)
    d = p - center
    return center + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])


def build(n=N, alpha=ALPHA, a_frac=A_FRAC, t_frac=T_FRAC, bevel=BEVEL, bevel_deg=BEVEL_DEG):
    """(16 枚の頂点の配列のリスト, 縁に触れる 2 枚かどうかのリスト, 回転の中心 A, 点対称の中心 M, β) を返す。
    リストの先頭が基本のピース（tile.csv に書き出すもの）。"""
    cot, tan = 1 / math.tan(alpha), math.tan(alpha)
    A = np.array([0.0, 1.0])
    F = np.array([0.0, 3.0])
    B = np.array([-2 * cot, 3.0])
    C = np.array([B[0] - 3 * tan, 0.0])
    E = np.array([C[0] - 2 * cot, 0.0])
    D = np.array([E[0], 2.0])
    theta = 2 * math.atan(1 / (4 * cot + 3 * tan))
    beta = theta / n
    M = (B + C) / 2

    def c(p):          # M に関する点対称
        return 2 * M - np.asarray(p)

    def rho(p, j=1):   # A のまわりに時計回りに jβ
        return rot(p, A, -j * beta)

    # くちばしの頂点 A_0 = A, A_1, …, A_n = F（D を中心とする円弧の上に等間隔）
    Ai = [rot(A, D, i * beta) for i in range(n + 1)]

    # 出っぱり（三角形 E・b_e・a_e）。向かいの扇のいちばん外の 1 枚の出っぱりが、点 A を覆うように決める
    b_world = A + t_frac * (rho(Ai[1], n + 1) - A)
    a_world = A + a_frac * (rot(A, D, -beta) - A)
    b_e = rho(c(b_world), -n)
    a_e = rho(c(a_world), -n)

    # 折れ線 S: A から E まで。頂点 A_i の手前に、向かいの扇の出っぱりがはまるへこみを入れる
    S = [A]
    for i in range(1, n + 1):
        S += [c(rho(a_e, n - i)), c(rho(b_e, n - i)), Ai[i]]
    g = math.radians(bevel_deg)
    F2 = F + bevel * np.array([-math.cos(g), math.sin(g)])   # 角 F の面取り（角 E は点対称に）
    S += [F2, B, C, c(F2), E]
    S1 = [rho(p) for p in S]

    # 基本のピース = S と ρ(S) の間。S を A → E、出っぱり、ρ(S) を逆向きに ρ(E) → A の手前まで
    tile = S + [b_e, a_e] + S1[:0:-1]

    polys, burnt = [], []
    for j in range(n + 1):                 # A のまわりの扇
        polys.append(np.array([rho(p, j) for p in tile]))
        burnt.append(j == n)
    for j in range(n + 1):                 # その点対称（D のまわりの扇）
        polys.append(np.array([c(rho(p, j)) for p in tile]))
        burnt.append(j == n)
    return polys, burnt, A, M, beta


def check(polys, burnt):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    P = [Polygon(q) for q in polys]
    print("単純な多角形:", all(p.is_valid for p in P))
    print("面積（最小〜最大）:", min(p.area for p in P), max(p.area for p in P))
    print("周長（最小〜最大）:", min(p.length for p in P), max(p.length for p in P))
    over = max(P[i].intersection(P[j]).area for i in range(len(P)) for j in range(i))
    U = unary_union([p.buffer(1e-9) for p in P])
    print("重なりの面積の最大:", over)
    print("型は 1 つの領域で穴なし:", U.geom_type == "Polygon" and len(U.interiors) == 0)
    print("面積の合計 − 型の面積:", sum(p.area for p in P) - U.area)
    print("縁までの距離:")
    for i, (p, b) in enumerate(zip(P, burnt)):
        print(f"  ピース {i:2d}: {p.distance(U.exterior):.6f}" + ("  ← 縁に触れる" if b else ""))


def draw(polys, burnt, A, M, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Patch, Rectangle

    D = 2 * M - A
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), gridspec_kw={"width_ratios": [2.2, 1, 1]})

    def paint(ax, lw):
        for q, b in zip(polys, burnt):
            ax.add_patch(Patch(q, closed=True, facecolor="#3B2216" if b else "#A9683A", edgecolor="#FFF4E0", linewidth=lw))
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    paint(axes[0], 0.8)
    pts = np.vstack(polys)
    axes[0].set_xlim(pts[:, 0].min() - 0.3, pts[:, 0].max() + 0.3)
    axes[0].set_ylim(pts[:, 1].min() - 0.3, pts[:, 1].max() + 0.3)
    axes[0].set_title("16 pieces (2 burnt)")
    h = 0.05
    for ax, P, name in ((axes[1], A, "A"), (axes[2], D, "D")):
        paint(ax, 1.2)
        ax.set_xlim(P[0] - h, P[0] + h)
        ax.set_ylim(P[1] - h, P[1] + h)
        ax.set_title(f"near {name} (width {2 * h})")
        for s in ax.spines.values():
            s.set_edgecolor("#F22A44")
            s.set_linewidth(2.5)
        axes[0].add_patch(Rectangle((P[0] - 0.15, P[1] - 0.15), 0.3, 0.3, fill=False, edgecolor="#F22A44", linewidth=1.5))
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="#E5F9FE")


if __name__ == "__main__":
    polys, burnt, A, M, beta = build()
    with open(HERE / "tile.csv", "w", encoding="utf-8") as f:
        f.write("x,y\n")
        for x, y in polys[0]:
            f.write(f"{x:.12f},{y:.12f}\n")
    print(f"頂点の数: {len(polys[0])}")
    print(f"回転の中心 A = ({A[0]:.12f}, {A[1]:.12f})、1 回の角度 β = {math.degrees(beta):.12f}°（時計回り）")
    print(f"点対称の中心 M = ({M[0]:.12f}, {M[1]:.12f})")
    if "--check" in sys.argv:
        check(polys, burnt)
    draw(polys, burnt, A, M, HERE / "pieces.png")

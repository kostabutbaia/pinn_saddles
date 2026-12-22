"""
3D Loss Landscape Visualisation — Separable Double-Well.

Plots the separable 4th-order double-well loss

    L(theta1, theta2) = 4*[(theta1^4 - theta1^2 + c*theta1) + (theta2^4 - theta2^2 + c*theta2)]

and traces the Minimum Energy Path (MEP) along the level curve through the
saddle point, illustrating how the MEP passes through the landscape.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.optimize import brentq


def main():
    def loss_profile(x, y):
        return 4 * (x**4 - x**2 + 0.544244 * x + y**4 - y**2 + 0.544 * y)

    def gx(t): return 4 * t**4 - 4 * t**2 + 4 * 0.544244 * t
    def gy(t): return 4 * t**4 - 4 * t**2 + 4 * 0.544 * t
    def gx_pp(t): return 48 * t**2 - 8
    def gy_pp(t): return 48 * t**2 - 8

    x_crit = sorted(r.real for r in np.roots([16, 0, -8, 4 * 0.544244]) if abs(r.imag) < 1e-8)
    y_crit = sorted(r.real for r in np.roots([16, 0, -8, 4 * 0.544   ]) if abs(r.imag) < 1e-8)

    x1 = x_crit[0]
    y2 = [t for t in y_crit if gy_pp(t) < 0][0]
    f_saddle = gx(x1) + gy(y2)

    def solve_branch(y, x1_ref):
        C = f_saddle - gy(y)
        return brentq(lambda xx: gx(xx) - C, x1_ref - 1.2, x1_ref + 1e-9, xtol=1e-13)

    ys = np.linspace(y2, y2 - 1.05, 150)
    xs = np.array([solve_branch(y, x1) for y in ys])
    zs = loss_profile(xs, ys)

    xg = np.linspace(-1.3, 0.6, 40)
    yg = np.linspace(-1.0, 0.9, 40)
    Xg, Yg = np.meshgrid(xg, yg)
    Zg = loss_profile(Xg, Yg)

    fig = plt.figure(figsize=(8, 6))
    ax  = fig.add_subplot(111, projection='3d')
    ax.plot_surface(Xg, Yg, Zg, cmap='coolwarm', alpha=0.85,
                    linewidth=0, antialiased=True, rstride=2, cstride=2)

    lift = 0.18
    ax.plot(xs, ys, zs + lift, color='black', linewidth=3.5, zorder=10)
    ax.plot([xs[-1]], [ys[-1]], [zs[-1] + lift],
            marker='>', markersize=8, markerfacecolor='red',
            markeredgecolor='red', linestyle='None', zorder=10)
    ax.plot([x1], [y2], [f_saddle + lift],
            marker='o', markersize=8, markerfacecolor='green',
            markeredgecolor='green', linestyle='None', zorder=10)
    ax.text(x1, y2, f_saddle + 0.5,
            "Saddle point\n" + r"$|\nabla L|=0$",
            fontsize=13, weight='bold', ha='left', zorder=11)
    ax.text(xs[len(xs)//2], ys[len(ys)//2], zs[len(zs)//2] + 0.8,
            r"$S_c$", fontsize=18, weight='bold', ha='left', zorder=11)
    ax.view_init(elev=30, azim=-60)
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig('loss_landscape_3d.svg', format='svg', bbox_inches='tight', pad_inches=-0.05)
    plt.show()


if __name__ == '__main__':
    main()

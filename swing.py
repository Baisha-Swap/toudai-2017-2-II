import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp


def simulate_swing(
    m=0.5,  # 導体棒の質量 [kg]
    L=0.4,  # 導体棒の長さ [m]
    l=0.8,  # 支点から導体棒までの長さ [m]
    g=9.81,  # 重力加速度 [m/s^2]
    B=0.6,  # 鉛直上向き一様磁場 [T]
    V=2.0,  # 電池の起電力 [V]
    R=1.5,  # 回路抵抗 [Ohm]
    theta0=0.2,  # 初期角度 [rad]
    omega0=0.0,  # 初期角速度 [rad/s]
    t_span=(0.0, 15.0),
    fps=60,
):
    def ode(t, state):
        theta, omega = state
        emf = V - B * L * l * omega * np.cos(theta)
        torque = -m * g * np.sin(theta) + (emf / R) * B * L * np.cos(theta)
        d_omega = torque / (m * l)
        return [omega, d_omega]

    num_points = int((t_span[1] - t_span[0]) * fps) + 1
    t_eval = np.linspace(t_span[0], t_span[1], num_points)
    sol = solve_ivp(
        ode,
        t_span=t_span,
        y0=[theta0, omega0],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    return sol.t, sol.y[0], sol.y[1]


def animate_swing(t, theta, omega, l=0.8, interval_ms=None, save_path=None):
    if interval_ms is None:
        dt = np.median(np.diff(t))
        interval_ms = dt * 1000.0

    x = l * np.sin(theta)
    y = -l * np.cos(theta)

    fig, (ax_anim, ax_angle) = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle("Electromagnetic Swing (Side View)", fontsize=13)

    # 左: 側面から見た質点アニメーション
    pad = l * 1.25
    ax_anim.set_xlim(-pad, pad)
    ax_anim.set_ylim(-pad, pad * 0.6)
    ax_anim.set_aspect("equal", adjustable="box")
    ax_anim.grid(True, alpha=0.3)
    ax_anim.set_xlabel("x [m]")
    ax_anim.set_ylabel("y [m]")
    ax_anim.set_title("Rod as Point Mass")

    # 基準となる円弧
    arc_ang = np.linspace(-np.pi, np.pi, 240)
    ax_anim.plot(
        l * np.sin(arc_ang), -l * np.cos(arc_ang), ":", color="lightgray", linewidth=1.0
    )

    ax_anim.scatter([0.0], [0.0], color="black", s=60, zorder=5, label="Pivot")
    (rod_line,) = ax_anim.plot(
        [0.0, x[0]], [0.0, y[0]], color="tab:gray", linewidth=2.0
    )
    (trail_line,) = ax_anim.plot(
        [], [], color="tab:purple", alpha=0.5, linewidth=1.5, label="Trail"
    )
    point_mass = ax_anim.scatter(
        [x[0]], [y[0]], color="tab:red", s=55, zorder=6, label="Conductor rod"
    )
    time_text = ax_anim.text(0.03, 0.94, "", transform=ax_anim.transAxes, fontsize=10)
    ax_anim.legend(loc="lower left")

    # 右: 角度 θ(t) のリアルタイム追従
    theta_deg = np.rad2deg(theta)
    ax_angle.set_xlim(t[0], t[-1])
    margin = max(10.0, 0.1 * (theta_deg.max() - theta_deg.min()))
    ax_angle.set_ylim(theta_deg.min() - margin, theta_deg.max() + margin)
    ax_angle.grid(True, alpha=0.3)
    ax_angle.set_xlabel("t [s]")
    ax_angle.set_ylabel(r"$\theta$ [deg]")
    ax_angle.set_title("Angle vs Time")

    (angle_line,) = ax_angle.plot([], [], color="tab:blue", linewidth=1.8)
    (angle_dot,) = ax_angle.plot([], [], "o", color="tab:red")

    trail_len = 90  # 残像フレーム数

    def update(frame):
        rod_line.set_data([0.0, x[frame]], [0.0, y[frame]])
        point_mass.set_offsets([[x[frame], y[frame]]])

        start = max(0, frame - trail_len)
        trail_line.set_data(x[start : frame + 1], y[start : frame + 1])

        angle_line.set_data(t[: frame + 1], theta_deg[: frame + 1])
        angle_dot.set_data([t[frame]], [theta_deg[frame]])

        time_text.set_text(
            f"t = {t[frame]:.2f} s, theta = {theta_deg[frame]:.1f} deg, omega = {omega[frame]:.2f} rad/s"
        )
        return rod_line, point_mass, trail_line, angle_line, angle_dot, time_text

    anim = FuncAnimation(
        fig,
        update,
        frames=len(t),
        interval=interval_ms,
        blit=False,
        repeat=True,
    )

    if save_path:
        # MP4保存には ffmpeg、GIF保存には pillow が必要
        if save_path.endswith(".gif"):
            anim.save(save_path, writer="pillow", fps=30)
        else:
            anim.save(save_path, writer="ffmpeg", fps=30)

    plt.tight_layout()
    plt.show()
    return anim


if __name__ == "__main__":
    params = dict(
        m=0.5,
        L=0.4,
        l=0.8,
        g=9.81,
        B=0.6,
        V=30.65625,
        R=1.5,
        theta0=0.9853981663776805,
        omega0=0.0,
        t_span=(0.0, 15.0),
        fps=60,
    )
    t, theta, omega = simulate_swing(**params)
    print("Calculation Completed. Move on to animation...")
    # MP4/GIFで保存したい場合は save_path="swing.gif" のように指定
    animate_swing(t, theta, omega, l=params["l"], save_path="swing.mp4")

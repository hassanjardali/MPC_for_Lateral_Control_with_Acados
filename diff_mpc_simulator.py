import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
from car_models import CarKinematicModel
from controllers import PIDController
from differentiable_mpc import diff_mpc as diff_mpc_mod
from differentiable_mpc.diff_mpc_controller import MPCController


# Initialization
last_closest_idx = 0
max_data_length = 500 
TUNED_PARAM_LABELS = ("Q_n", "Q_ndot", "Q_psi", "Q_psidot", "Q_delta", "R", "Q_beta")

# Function to read the raceline from CSV
def load_raceline(file_path):
    """
    Load raceline from a CSV file. CSV should have columns: x, y, desired_vel.
    """
    return pd.read_csv(file_path)


def _format_nominal_p_global_text():
    d = diff_mpc_mod.mpc_params_dict
    cp = diff_mpc_mod.car_params_dict
    Q = np.asarray(d["Q"], dtype=float)
    R = np.asarray(d["R"], dtype=float)
    Qb = np.asarray(d["Q_beta"], dtype=float)
    return (
        "nominal p_global (cost)\n"
        f"  Q      = {np.array2string(Q, precision=4, floatmode='fixed')}\n"
        f"  R      = {np.array2string(R, precision=4, floatmode='fixed')}\n"
        f"  Q_beta = {np.array2string(Qb, precision=4, floatmode='fixed')}\n"
        f"Tf={d['Tf']}  N={d['N']}  |  C_af={cp['C_af']:.0f}  C_ar={cp['C_ar']:.0f}"
    )


def _current_tuned_p_global():
    tuner = getattr(diff_mpc_mod, "tuner", None)
    if tuner is not None and hasattr(tuner, "theta"):
        return np.asarray(tuner.theta, dtype=float).copy()

    d = diff_mpc_mod.mpc_params_dict
    return np.hstack([
        np.asarray(d["Q"], dtype=float),
        np.asarray(d["R"], dtype=float),
        np.asarray(d["Q_beta"], dtype=float),
    ])


def _plot_tuned_parameter_history(param_time_data, param_history):
    if not param_time_data or not param_history:
        return

    params = np.asarray(param_history, dtype=float)
    times = np.asarray(param_time_data[: len(params)], dtype=float)
    if params.ndim != 2 or params.shape[1] != len(TUNED_PARAM_LABELS):
        return

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    fig.suptitle("Tuned MPC Parameter History")

    q_ax, r_ax, beta_ax = axes
    for idx, label in enumerate(TUNED_PARAM_LABELS[:5]):
        q_ax.plot(times, params[:, idx], label=label)
        q_ax.scatter(times[-1], params[-1, idx], s=18)
    q_ax.set_ylabel("Q")
    q_ax.grid(True, alpha=0.3)
    q_ax.legend(ncol=3, fontsize=8)

    r_ax.plot(times, params[:, 5], label=TUNED_PARAM_LABELS[5], color="tab:orange")
    r_ax.scatter(times[-1], params[-1, 5], s=18, color="tab:orange")
    r_ax.set_ylabel("R")
    r_ax.grid(True, alpha=0.3)
    r_ax.legend(fontsize=8)

    beta_ax.plot(times, params[:, 6], label=TUNED_PARAM_LABELS[6], color="tab:green")
    beta_ax.scatter(times[-1], params[-1, 6], s=18, color="tab:green")
    beta_ax.set_xlabel("Time (s)")
    beta_ax.set_ylabel("Q_beta")
    beta_ax.grid(True, alpha=0.3)
    beta_ax.legend(fontsize=8)

    start = params[0]
    end = params[-1]
    change_text = "\n".join(
        f"{label}: {s:.4g} -> {e:.4g} ({e - s:+.3g})"
        for label, s, e in zip(TUNED_PARAM_LABELS, start, end)
    )
    fig.text(
        0.99, 0.5, change_text,
        ha="right", va="center", fontsize=8, family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )
    fig.tight_layout(rect=[0, 0, 0.82, 0.95])


def animate_simulation(car, path, pid, mpc_controller, dt=0.01, max_time=200.0, search_window=10, num_points = 100, N_pred=45, plots_only_complete_lap=False, render_steps=5):
    
    path_points = path.to_numpy()
    has_raceline_speed = path_points.shape[1] > 2
    if plots_only_complete_lap:
        fig, (ax2, ax3, ax4) = plt.subplots(1, 3, figsize=(18, 4))
        mpc_params_ann = ax2.text(
            0.02, 0.98, _format_nominal_p_global_text(),
            transform=ax2.transAxes, fontsize=8, va="top", family="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85),
        )
    else:
        # Create a figure with GridSpec for the layout
        fig = plt.figure(figsize=(18, 8))  # Adjust the figure size as needed
        gs = GridSpec(2, 3, height_ratios=[2, 1])  # 2 rows, 3 columns, with different height ratios
        ax1 = fig.add_subplot(gs[0, :])

        # Plot raceline on the main subplot
        ax1.plot(path_points[:, 0], path_points[:, 1], 'r--', label='Raceline')
        car_path, = ax1.plot([], [], 'b-', label='Car Path')
        car_position, = ax1.plot([], [], 'bo', label='Car Position')
        orientation_quiver = ax1.quiver(car.x, car.y, np.cos(car.yaw), np.sin(car.yaw), scale=50, color='blue')
        # Initialize predicted orientation quiver with zeros
        x_pred_initial = np.zeros(N_pred)
        y_pred_initial = np.zeros(N_pred)
        u_pred_initial = np.zeros(N_pred)
        v_pred_initial = np.zeros(N_pred)
        predicted_orientation_quiver = ax1.quiver(
            x_pred_initial, y_pred_initial, u_pred_initial, v_pred_initial,
            scale=80, color='cyan', label='Predicted Orientation'
        )
        # Add a plot for predicted positions
        predicted_line, = ax1.plot([], [], 'c-', label='Predicted Path')

        # Plot for the path segment
        path_segment_line, = ax1.plot([], [], 'go-', label='Path Segment')  # 'go-' for green circles with lines

        # Set axis limits and labels for raceline plot
        ax1.set_xlim(min(path_points[:, 0]) - 10, max(path_points[:, 0]) + 10)
        ax1.set_ylim(min(path_points[:, 1]) - 10, max(path_points[:, 1]) + 10)
        ax1.set_xlabel("X")
        ax1.set_ylabel("Y")
        ax1.legend()
        ax1.set_title("Real-Time Car Simulation with lateral MPC and PID Controllers")
        ax1.axis('equal')

        # Lower row for velocity, steering angle, and cross-track error (side-by-side plots)
        ax2 = fig.add_subplot(gs[1, 0])  # First column for velocity
        ax3 = fig.add_subplot(gs[1, 1])  # Second column for steering angle
        ax4 = fig.add_subplot(gs[1, 2])  # Third column for cross-track error

        mpc_params_ann = ax1.text(
            0.02, 0.98, _format_nominal_p_global_text(),
            transform=ax1.transAxes, fontsize=8, va="top", family="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85),
        )

    # Data lists for velocity, steering angle, and cross-track error (CTE)
    time_data = []
    current_velocity_data = []
    target_velocity_data = []
    steering_angle_data = []
    cte_data = []

    # Velocity plot
    velocity_line, = ax2.plot([], [], 'b-', label='Current Velocity (m/s)')
    target_velocity_line, = ax2.plot([], [], 'r-', label='Target Velocity (m/s)')
    ax2.set_xlim(0, max_time)
    ax2.set_ylim(0, max(path_points[:, 2]) + 25)  # Adjust y-limit based on target velocity
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Velocity (m/s)")
    ax2.legend()
    ax2.set_title("Velocity Tracking")

    # Steering angle plot
    steering_angle_line, = ax3.plot([], [], 'g-', label='Steering Angle (rad)')
    ax3.set_xlim(0, max_time)
    ax3.set_ylim(-0.1, 0.1)  
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Steering Angle (rad)")
    ax3.legend()
    ax3.set_title("Steering Angle")

    # Cross-track error plot
    cte_line, = ax4.plot([], [], 'm-', label='Cross-Track Error (m)')
    ax4.set_xlim(0, max_time)
    ax4.set_ylim(-2, 2)  
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("CTE (m)")
    ax4.legend()
    ax4.set_title("Cross-Track Error")

    if not plots_only_complete_lap:
        mpc_params_ann.set_animated(True)

    # History of car path
    history = []
    param_time_data = [0.0]
    param_history = [_current_tuned_p_global()]

    def compute_cte(car, path_points, closest_idx):
        # Car's current position
        car_position = np.array([car.x, car.y])
        
        # Set `point1` and `point2` based on `closest_idx` boundaries efficiently
        if closest_idx == 0:
            point1, point2 = path_points[0, :2], path_points[1, :2]
        elif closest_idx == len(path_points) - 1:
            point1, point2 = path_points[-2, :2], path_points[-1, :2]
        else:
            point1, point2 = path_points[closest_idx - 1, :2], path_points[closest_idx + 1, :2]
        
        # Calculate segment vector and car-to-point1 vector
        segment_vector = point2 - point1
        point_to_car = car_position - point1
        
        # Pre-compute dot products for projection
        segment_length_squared = np.dot(segment_vector, segment_vector)
        
        # Handle edge case where segment length is ze
        if segment_length_squared == 0:
            return np.linalg.norm(point_to_car)
        
        # Compute projection factor (clamped between 0 and 1)
        projection_factor = max(0, min(1, np.dot(point_to_car, segment_vector) / segment_length_squared))
        
        # Closest point on segment and CTE calculation
        closest_point_on_segment = point1 + projection_factor * segment_vector
        cte = np.linalg.norm(car_position - closest_point_on_segment)
        
        return cte



    def compute_closest_idx():
        global last_closest_idx
        # Determine the search range based on the last closest index
        search_start = max(last_closest_idx - search_window, 0)
        search_end = min(last_closest_idx + search_window, len(path_points))

        # Calculate distances within the search range only
        distances = np.linalg.norm(path_points[search_start:search_end, :2] - np.array([car.x, car.y]), axis=1)
        closest_idx = search_start + np.argmin(distances)  # Get the index within the entire path

        if min(distances) > 10:
            closest_idx = np.argmin(np.linalg.norm(path_points[:, :2] - np.array([car.x, car.y]), axis=1))
        # Update last closest index for the next frame
        last_closest_idx = closest_idx
        return closest_idx

    def step_once(frame):
        closest_idx = compute_closest_idx()
        # Extract a subset of path points to send to the controller
        # Wrap the start and end indices for a closed-loop path
        total_points = len(path_points)
        start_idx = (closest_idx - 1) % total_points
        end_idx = (closest_idx + num_points) % total_points

        # Handle the case where end_idx is less than start_idx due to wrapping
        if end_idx < start_idx:
            path_segment = np.vstack((path_points[start_idx:], path_points[:end_idx]))
        else:
            path_segment = path_points[start_idx:end_idx]

        # Update the path segment line plot
        if not plots_only_complete_lap:
            path_segment_line.set_data(path_segment[:, 0], path_segment[:, 1])

        # Compute cross-track error (CTE)
        cte = compute_cte(car, path_points, closest_idx)
        cte_data.append(cte)

        # PID controller for velocity (from raceline desired speed)
        if has_raceline_speed:
            target_velocity = path_points[closest_idx, 2]
        else:
            target_velocity = car.velocity
        throttle = pid.compute(target_velocity, car.velocity, dt)
        steering_angle, predicted_positions = mpc_controller.get_lateral_control(car, dt, closest_idx)

        mpc_params_ann.set_text(_format_nominal_p_global_text())
        param_time_data.append((frame + 1) * dt)
        param_history.append(_current_tuned_p_global())
        
        steering_angle_data.append(steering_angle)
        

        # Update the car state
        car.update_state(throttle, steering_angle, dt)

        # Record history for visualization
        history.append((car.x, car.y))

        # Update car path and position on the plot
        if not plots_only_complete_lap:
            car_path.set_data([p[0] for p in history], [p[1] for p in history])
            car_position.set_data([car.x], [car.y])
            predicted_line.set_data(predicted_positions[:, 0], predicted_positions[:, 1])

        # Extract predicted positions and yaw angles
        x_pred = predicted_positions[:, 0]
        y_pred = predicted_positions[:, 1]
        yaw_pred = predicted_positions[:, 2]

        # Compute the components for the quiver arrows
        u_pred = np.cos(yaw_pred)
        v_pred = np.sin(yaw_pred)

        # Update predicted orientation quiver
        if not plots_only_complete_lap:
            predicted_orientation_quiver.set_offsets(np.c_[x_pred, y_pred])
            predicted_orientation_quiver.set_UVC(u_pred, v_pred) 

            # Update car orientation arrow
            orientation_quiver.set_offsets(np.array([[car.x, car.y]]))
            orientation_quiver.set_UVC(np.cos(car.yaw), np.sin(car.yaw))
        
        
        # Update time data
        time_data.append(frame * dt)
        current_velocity_data.append(car.velocity)
        target_velocity_data.append(target_velocity)

        # Keep all plotted time-series aligned to avoid shape mismatches in blitting.
        series_len = min(
            len(time_data),
            len(current_velocity_data),
            len(target_velocity_data),
            len(steering_angle_data),
            len(cte_data),
        )
        time_plot = time_data[:series_len]

        # Update velocity plot
        velocity_line.set_data(time_plot, current_velocity_data[:series_len])
        target_velocity_line.set_data(time_plot, target_velocity_data[:series_len])

        # Update steering angle plot
        steering_angle_line.set_data(time_plot, steering_angle_data[:series_len])

        # Update cross-track error plot
        cte_line.set_data(time_plot, cte_data[:series_len])



        # Check if data lists have reached the maximum limit
        if (not plots_only_complete_lap) and len(time_data) > max_data_length:
            # Clear all data lists
            time_data.clear()
            current_velocity_data.clear()
            target_velocity_data.clear()
            steering_angle_data.clear()
            cte_data.clear()

        if plots_only_complete_lap:
            return closest_idx
        return (
            car_path, car_position, predicted_line, orientation_quiver, predicted_orientation_quiver,
            velocity_line, target_velocity_line, steering_angle_line, cte_line, path_segment_line,
            mpc_params_ann,
        )

    sim_frame = 0

    def update(_):
        nonlocal sim_frame
        artists = None
        for _ in range(max(1, int(render_steps))):
            artists = step_once(sim_frame)
            sim_frame += 1
        return artists

    if plots_only_complete_lap:
        max_frames = max(int(max_time / dt), len(path_points) * 5)
        start_idx = compute_closest_idx()
        prev_idx = start_idx
        wrapped_once = False
        min_frames_before_wrap_check = max(50, len(path_points) // 4)
        for frame in range(max_frames):
            closest_idx = step_once(frame)
            if frame > min_frames_before_wrap_check and prev_idx > (len(path_points) * 0.9) and closest_idx < (len(path_points) * 0.1):
                wrapped_once = True
            prev_idx = closest_idx
            if wrapped_once and abs(closest_idx - start_idx) <= search_window:
                break
        if time_data:
            total_time = time_data[-1]
            ax2.set_xlim(0, total_time)
            ax3.set_xlim(0, total_time)
            ax4.set_xlim(0, total_time)
    else:
        interval_ms = 1
        total_render_frames = int(max_time / dt / max(1, int(render_steps)))
        ani = FuncAnimation(fig, update, frames=total_render_frames, interval=interval_ms, blit=True)
    plt.tight_layout()
    if plots_only_complete_lap:
        _plot_tuned_parameter_history(param_time_data, param_history)
        plt.show()
    else:
        plt.show()
        _plot_tuned_parameter_history(param_time_data, param_history)
        plt.show()



# Main Function to run the simulation
def main():
    # Load raceline
    raceline = load_raceline('./racelines/raceline_PP.csv')
    raceline_points = raceline.to_numpy()

    # Initialize car state to the first point of the raceline,
    # with yaw calculated from the heading at the closest available segment.
    try:
        x0 = float(raceline_points[0, 0])
        y0 = float(raceline_points[0, 1])
    except (IndexError, KeyError, TypeError, ValueError):
        raise RuntimeError("Failed to load initial car position from raceline array.")

    if raceline_points.shape[0] > 1:
        try:
            dx = float(raceline_points[1, 0]) - float(raceline_points[0, 0])
            dy = float(raceline_points[1, 1]) - float(raceline_points[0, 1])
            yaw0 = np.arctan2(dy, dx)
        except Exception as e:
            yaw0 = 0.0
    else:
        yaw0 = 0.0
 
    kinematic_car = CarKinematicModel(x=x0, y=y0, yaw=yaw0, velocity=0.0)
    
    # Controllers
    pid = PIDController(kp=18.0, ki=0.25, kd=1.0)
    mpc_controller = MPCController()
    n_pred = mpc_controller.N + 1

    # Run simulation
    animate_simulation(kinematic_car, raceline, pid, mpc_controller, dt=0.01, N_pred=n_pred, render_steps=5)


# Run the main function
if __name__ == "__main__":
    main()

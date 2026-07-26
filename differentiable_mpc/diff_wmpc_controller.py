import numpy as np
import pandas as pd
from . import diff_wmpc as diff_mpc
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from casadi import interpolant


class MPCController:
    def __init__(self, track_file="./racelines/raceline_PP.csv"):
        self.track_file = track_file
        self.s0, self.kapparef, self.x_ref, self.y_ref, self.v_ref = self.getTrack(track_file)
        self.pathlength = self.s0[-1]
        
        self.Tf = 2.0 # prediction horizon
        self.N = 45   # number of discretization steps
        self.T = 10.0  # maximum simulation time[s]
        self.sref_N = 3  # reference for final reference progress

        # Reuse module singletons (same nominal solver as diff_mpc.tuner)
        self.constraint = diff_mpc.constraint
        self.model = diff_mpc.model
        self.acados_solver = diff_mpc.acados_solver
        self.sensitivity_solver = diff_mpc.sensitivity_solver

        # Extend the track for smooth interpolation
        length = len(self.s0)
        self.s0_extended = np.append(self.s0, [self.s0[length - 1] + self.s0[1:length]])
        kapparef_extended = np.append(self.kapparef, self.kapparef[1:length])
        self.s0_extended = np.append(
            -self.s0[length - 2] + self.s0[length - 81 : length - 2], self.s0_extended
        )
        kapparef_extended = np.append(self.kapparef[length - 80 : length - 1], kapparef_extended)

        # Compute spline interpolations
        self.kapparef_s = interpolant("kapparef_s", "bspline", [self.s0_extended], kapparef_extended)

        self.spline_x = CubicSpline(self.s0, self.x_ref)
        self.spline_y = CubicSpline(self.s0, self.y_ref)

        # Dimensions
        self.nx = self.model.x.size()[0]
        self.nu = self.model.u.size()[0]
        self.ny = self.nx + self.nu
        self.Nsim = int(self.T * self.N / self.Tf)

        # Initialize data structs
        self.simX = np.zeros((self.Nsim, self.nx))
        self.simU = np.zeros((self.Nsim, self.nu))
        self.s0_car = self.model.x0[0]
        self.tcomp_sum = 0
        self.tcomp_max = 0

        self.current_D = 0.0
        self.current_delta = 0.0

        self.D_ref = 0.0
        self.delta_ref = 0.0

        self.throttle_kp = 1.0

        self.dt = self.Tf / self.N  # Time step for each prediction
        self.kappa_prev = 0.0

    
    def getTrack(self, track_file):
        # Read the CSV file (no header: x, y, desired_vel)
        data = pd.read_csv(track_file, header=None)
        x = data.iloc[:, 0].to_numpy()
        y = data.iloc[:, 1].to_numpy()
        
        # Compute arc lengths (s0)
        s0 = [0]
        for i in range(1, len(x)):
            dx = x[i] - x[i - 1]
            dy = y[i] - y[i - 1]
            ds = np.hypot(dx, dy)
            s0.append(s0[-1] + ds)
        s0 = np.array(s0)
        
        # Compute curvatures (kapparef)
        kapparef = []
        for i in range(1, len(x) - 1):
            x1, y1 = x[i - 1], y[i - 1]
            x2, y2 = x[i], y[i]
            x3, y3 = x[i + 1], y[i + 1]
            kappa = self.compute_curvature(x1, y1, x2, y2, x3, y3)
            kapparef.append(kappa)
        # Pad kapparef to match the length of s0
        kapparef = [kapparef[0]] + kapparef + [kapparef[-1]]
        kapparef = np.array(kapparef)
        
        return s0, kapparef, x, y, data.iloc[:, 2].to_numpy()

    def compute_curvature(self, x1, y1, x2, y2, x3, y3):
        dx12 = x2 - x1
        dy12 = y2 - y1
        dx23 = x3 - x2
        dy23 = y3 - y2
        dx13 = x3 - x1
        dy13 = y3 - y1

        numerator = 2.0 * (dx12 * dy23 - dy12 * dx23)
        denominator = np.hypot(dx12, dy12) * np.hypot(dx23, dy23) * np.hypot(dx13, dy13)

        return numerator / denominator if denominator > 1e-9 else 0.0
    
    def cartesian_to_frenet(self, car, closest_idx):
        x = car.x
        y = car.y
        theta = car.yaw 

        # Efficient search for closest s by minimizing the distance to the spline curve
        s_closest = self.find_closest_s(x, y, closest_idx)
        closest_point = np.array([self.spline_x(s_closest), self.spline_y(s_closest)])
        
        # Compute lateral deviation 'n'
        dx = x - closest_point[0]
        dy = y - closest_point[1]
        
        # Compute path tangent angle
        path_tangent_x = self.spline_x(s_closest, 1)  # First derivative of x wrt s
        path_tangent_y = self.spline_y(s_closest, 1)  # First derivative of y wrt s
        path_angle = np.arctan2(path_tangent_y, path_tangent_x)

        # Lateral deviation 'n' is the perpendicular distance from the point to the path
        n = dx * np.sin(path_angle) - dy * np.cos(path_angle)
        n = -n
        alpha = theta - path_angle
        alpha = (alpha + np.pi) % (2 * np.pi) - np.pi
        s_closest = s_closest % self.pathlength

        return s_closest, n, alpha, closest_idx
    
    def find_closest_s(self, x, y, closest_idx):
        """
        Finds the closest arc-length parameter `s` on the track to the car's current position.
        Uses a refined local search around the last known closest index.
        """
        search_range = 10
        idx_start = max(0, closest_idx - search_range)
        idx_end = min(len(self.s0) - 1, closest_idx + search_range)

        # Define a function to minimize: distance from (x, y) to the spline at s
        def distance_to_s(s):
            x_s = self.spline_x(s)
            y_s = self.spline_y(s)
            return np.hypot(x - x_s, y - y_s)

        result = minimize_scalar(distance_to_s, bounds=(self.s0[idx_start], self.s0[idx_end]), method='bounded')
        return result.x

    
    def frenet_to_cartesian(self, s_list, n_list, theta_list, car):
        """
        Converts lists of Frenet coordinates (s_list, n_list) to Cartesian coordinates (x_list, y_list).
        Returns arrays of x and y positions corresponding to the Frenet coordinates.
        """
        x_list = []
        y_list = []
        yaw_list = []

    
        for s, n, theta in zip(s_list, n_list, theta_list):

            n = -n
            x_s = self.spline_x(s)
            y_s = self.spline_y(s)
            
            dx_ds = self.spline_x(s, 1)
            dy_ds = self.spline_y(s, 1)
            path_angle = np.arctan2(dy_ds, dx_ds)
            
            normal_angle = path_angle + np.pi / 2
            x = x_s - n * np.cos(normal_angle)
            y = y_s - n * np.sin(normal_angle)
            yaw = path_angle
            x_list.append(x)
            y_list.append(y)
            yaw_list.append(theta + yaw)
        
        return np.array(x_list), np.array(y_list), np.array(yaw_list)
    
    def get_lateral_control(self, car, dt, closest_idx):
        # ── Frenet state ──────────────────────────────────────────────────────
        s, n, psi, min_idx = self.cartesian_to_frenet(car, closest_idx)

        delta     = self.current_delta
        v_car     = car.velocity
        local_vy  = getattr(car, "vy", 0.0)
        ndot      = v_car * np.sin(psi) + local_vy * np.cos(psi)
        omega_yaw = getattr(car, "omega_yaw", getattr(car, "yaw_rate", 0.0))
        psidot    = omega_yaw - self.kappa_prev * v_car
        x0        = np.array([n, ndot, psi, psidot, delta])

        # Fix initial condition
        self.acados_solver.set(0, "lbx", x0)
        self.acados_solver.set(0, "ubx", x0)

        N             = self.N
        dt_horizon    = self.dt
        planner_delay = 0.005

        s_pred     = np.zeros(N + 1)
        v_pred     = np.zeros(N + 1)
        kappa_pred = np.zeros(N + 1)
        s_pred[0]  = s + planner_delay * v_car

        velocity_error = (
            self.v_ref[closest_idx] - v_car
            if 0 <= closest_idx < len(self.v_ref) else 0.0
        )
        v_pred[0] = max(v_car, 6.7)

        C_af          = diff_mpc.car_params_dict["C_af"]
        C_ar          = diff_mpc.car_params_dict["C_ar"]
        banking_angle = getattr(car, "roll", 0.0)

        # ── Horizon parameter sweep ───────────────────────────────────────────
        for j in range(N):
            s_pred[j + 1] = np.mod(
                s_pred[j] + v_pred[j] * dt_horizon, self.pathlength
            )
            kappa_pred[j] = self.kapparef_s(s_pred[j]).full().flatten()[0]

            idx = int(np.searchsorted(self.s0, s_pred[j], side="left"))
            v_pred[j + 1] = (
                max(self.v_ref[idx] - velocity_error, 6.7)
                if idx < len(self.v_ref) else v_pred[j]
            )

            delta_ff  = np.arctan(diff_mpc.car_params_dict["L"] * kappa_pred[j])
            x_ref_j   = np.array([0.0, 0.0, 0.0, 0.0, delta_ff])
            u_ref_j   = np.array([0.0])
            p_stage   = np.hstack([
                v_pred[j], kappa_pred[j], banking_angle,
                C_af, C_ar, x_ref_j, u_ref_j
            ])
            self.acados_solver.set(j, "p", p_stage)

        # ── Terminal stage ────────────────────────────────────────────────────
        kappa_pred[N] = self.kapparef_s(s_pred[N]).full().flatten()[0]
        delta_ff_N    = np.arctan(diff_mpc.car_params_dict["L"] * kappa_pred[N])
        x_ref_N       = np.array([0.0, 0.0, 0.0, 0.0, delta_ff_N])
        u_ref_N       = np.array([0.0])
        p_stage_N     = np.hstack([
            v_pred[N], kappa_pred[N], banking_angle,
            C_af, C_ar, x_ref_N, u_ref_N
        ])
        self.acados_solver.set(N, "p", p_stage_N)

        # ── Policy forward: build observation from upcoming horizon ───────────
        # Observation is the *car's actual speed* + 5 curvature samples ahead.
        # Conditioning on v_car (not the raceline target profile) keeps the
        # policy responsive at any commanded v_max, including well below v_ref.
        obs_indices = np.linspace(0, N - 1, 5, dtype=int)   # [0, 11, 22, 33, 44]
        o_k         = np.concatenate(([float(v_car)], kappa_pred[obs_indices]))
        theta_k     = diff_mpc.tuner.get_weights(o_k)
        self.acados_solver.set_p_global_and_precompute_dependencies(theta_k)

        # ── Solve ─────────────────────────────────────────────────────────────
        status = self.acados_solver.solve()

        if status != 0:
            print(f"[MPC] acados status={status} — holding previous steering.")
            # Return last known good command; do NOT call tuner
            predicted_states = np.array([
                self.acados_solver.get(i, "x") for i in range(N + 1)
            ])
            n_pred   = predicted_states[:, 0]
            psi_pred = predicted_states[:, 2]
            x_pred, y_pred, yaw_pred = self.frenet_to_cartesian(
                s_pred, n_pred, psi_pred, car
            )
            predicted_poses = np.vstack((x_pred, y_pred, yaw_pred)).T
            return self.current_delta, predicted_poses

        # ── Tuner buffer push (no-op outside pretrain mode) ──────────────────
        diff_mpc.tuner.maybe_store_step(x0, o_k, theta_k)

        # ── Extract control ───────────────────────────────────────────────────
        x1_sol             = self.acados_solver.get(1, "x")
        delta_opt          = float(np.asarray(x1_sol).flat[4])
        self.current_delta = delta_opt

        # ── Predicted trajectory ──────────────────────────────────────────────
        predicted_states = np.array([
            self.acados_solver.get(i, "x") for i in range(N + 1)
        ])
        n_pred   = predicted_states[:, 0]
        psi_pred = predicted_states[:, 2]
        self.kappa_prev = kappa_pred[1] if N >= 1 else kappa_pred[0]

        x_pred, y_pred, yaw_pred = self.frenet_to_cartesian(
            s_pred, n_pred, psi_pred, car
        )
        predicted_poses = np.vstack((x_pred, y_pred, yaw_pred)).T

        return delta_opt, predicted_poses
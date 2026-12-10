"""Proprioception / gripper / torque features from a DROID trajectory.h5.
Never reads observation/controller_info/* (contains the operator's success/failure button = label leak)
or timestamps."""
import h5py, numpy as np

def _stats(x, name):
    x = np.asarray(x, float)
    return {f"{name}_mean": x.mean(), f"{name}_std": x.std(), f"{name}_max": x.max(),
            f"{name}_min": x.min(), f"{name}_p90": np.percentile(x, 90)}

def droid_features(path, frac=1.0):
    """frac < 1 keeps only the first `frac` of the episode (robustness test)."""
    f = h5py.File(path, "r")
    rs = f["observation/robot_state"]
    T0 = len(rs["gripper_position"]); e = max(10, int(round(T0 * frac)))
    cart = rs["cartesian_position"][:e]          # (T,6)
    q = rs["joint_positions"][:e]; qd = rs["joint_velocities"][:e]
    g = rs["gripper_position"][:e]               # 0 open .. 1 closed
    tau_m = rs["motor_torques_measured"][:e]; tau_c = rs["joint_torques_computed"][:e]
    act_cart = f["action/cartesian_position"][:e]; act_g = f["action/gripper_position"][:e]
    T = len(g); feat = {"length": T}
    v = np.linalg.norm(np.diff(cart[:, :3], axis=0), axis=1) * 15.0   # 15 Hz -> m/s
    feat["path_len"] = v.sum() / 15.0
    feat["net_disp"] = np.linalg.norm(cart[-1, :3] - cart[0, :3])
    feat["start_end_ratio"] = feat["net_disp"] / (feat["path_len"] + 1e-6)
    feat.update(_stats(v, "ee_speed"))
    feat["idle_frac"] = float((v < 0.01).mean())
    feat.update(_stats(np.linalg.norm(qd, axis=1), "qd_norm"))
    feat["z_min"] = cart[:, 2].min(); feat["z_range"] = np.ptp(cart[:, 2])
    feat["rot_path"] = np.abs(np.diff(np.unwrap(cart[:, 3:], axis=0), axis=0)).sum()
    # gripper
    closed = g > 0.5
    feat["grip_max"] = g.max(); feat["grip_final"] = g[-1]; feat["grip_mean"] = g.mean()
    feat["grip_closed_frac"] = closed.mean()
    feat["grip_n_toggles"] = int(np.abs(np.diff(closed.astype(int))).sum())
    feat["grip_closed_at_end"] = float(closed[-5:].mean())
    # commanded vs achieved gripper: closed command but gripper not fully closed => holding something
    holding = (act_g > 0.8) & (g < 0.9) & (g > 0.1)
    feat["grip_holding_frac"] = holding.mean()
    feat["grip_track_err"] = np.abs(act_g - g).mean()
    # tracking error between commanded and achieved pose (contact / obstruction proxy)
    feat.update(_stats(np.linalg.norm(act_cart[:, :3] - cart[:, :3], axis=1), "pos_track_err"))
    # torques: external-load proxy = measured - model-computed torque
    ext = np.linalg.norm(tau_m - tau_c, axis=1)
    feat.update(_stats(ext, "tau_ext"))
    feat.update(_stats(np.linalg.norm(tau_m, axis=1), "tau_meas"))
    feat["tau_ext_last20_mean"] = ext[-max(1, T // 5):].mean()
    feat["tau_ext_peak_count"] = int((ext > ext.mean() + 3 * ext.std()).sum())
    # temporal profile: activity in 4 quarters
    for i, chunk in enumerate(np.array_split(v, 4)):
        feat[f"speed_q{i}"] = chunk.mean() if len(chunk) else 0.0
    return {k: float(v) for k, v in feat.items()}

GROUPS = {
    "length": ["length"],
    "motion": ["length", "path_len", "net_disp", "start_end_ratio", "ee_speed_mean", "ee_speed_max",
               "idle_frac", "qd_norm_mean", "rot_path"],
}
def proprio_cols(cols, torque=True):
    return [c for c in cols if torque or not (c.startswith("tau") )]

def common_features(pos, grip, hz):
    """Robot-agnostic features used for cross-dataset transfer.
    pos: (T,3) end-effector position (any unit), grip: (T,) closedness in [0,1]."""
    pos = np.asarray(pos, float); grip = np.asarray(grip, float)
    v = np.linalg.norm(np.diff(pos, axis=0), axis=1) * hz
    path = v.sum() / hz; disp = np.linalg.norm(pos[-1] - pos[0])
    closed = grip > 0.5
    f = {"c_path_len": path, "c_net_disp": disp, "c_start_end_ratio": disp / (path + 1e-6),
         "c_speed_mean": v.mean(), "c_speed_max": v.max(), "c_idle_frac": (v < 0.1 * v.max()).mean(),
         "c_z_range": np.ptp(pos[:, 2]), "c_grip_mean": grip.mean(), "c_grip_final": grip[-1],
         "c_grip_toggles": np.abs(np.diff(closed.astype(int))).sum(), "c_grip_closed_frac": closed.mean()}
    for i, ch in enumerate(np.array_split(v, 4)):
        f[f"c_speed_q{i}"] = ch.mean()
    return {k: float(x) for k, x in f.items()}

def droid_common(path):
    f = h5py.File(path, "r"); rs = f["observation/robot_state"]
    return common_features(rs["cartesian_position"][:, :3], rs["gripper_position"][:], 15.0)

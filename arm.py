import os
import time
import numpy as np
from scipy.spatial.transform import Rotation
from rokae_python_wrapper.rokae_kinematics.transform_utils import pose_to_transform, transform_to_pose
from lerobot.processor.core import TransitionKey as K
from lerobot_teleoperator_rokae.devices.pico.pipeline import build_pico_arm_pipeline
from lerobot_teleoperator_rokae.teleop_common.config import arm_config
from rokae_python_wrapper.rokae_zmq_client import RokaeZmqClient

ARMS = {
    "left": (5555, os.getenv("ROKAE_LEFT_IP", "").strip()),
    "right": (5556, os.getenv("ROKAE_RIGHT_IP", "").strip()),
}
if not all(ip for _, ip in ARMS.values()):
    raise RuntimeError("请先设置左右控制柜地址 ROKAE_LEFT_IP 和 ROKAE_RIGHT_IP")
if ARMS["left"][1] == ARMS["right"][1]:
    raise RuntimeError("左右控制柜地址不能相同")
FIELDS = ["joint_pos_real", "cart_pos_real", "psi", "gripper_pos"]
DT = .017  # PICO 60 Hz rounded to whole SDK milliseconds.
TRACK_TOL = .00035

class ArmClient(RokaeZmqClient):
    def stop_realtime_loop(self):
        # Stopping the SDK loop also drains the state receiver.
        self._request("stop_realtime_loop", timeout_seconds=5.0)
        if self.is_in_realtime_loop():
            raise RuntimeError("停止回执后实时循环仍在运行")

def client(side):
    return ArmClient(address=f"ipc:///tmp/rokae_server_{ARMS[side][0]}", timeout=.35)

def check_stationary(c):
    # Use the same tolerance as endpoint tracking, before enabling RT.
    samples = []
    for _ in range(26):
        samples.append(c.get_state(["joint_pos_live"])["joint_pos_live"])
        time.sleep(.02)
    spread = np.ptp(samples,axis=0)
    j = int(np.argmax(spread))
    if not spread[j] < TRACK_TOL:
        raise ValueError(f"J{j+1} 静止读数波动 {np.degrees(spread[j]):.4f}°，请检查示教器")

def displacement(before, after):
    a, b = pose_to_transform(before), pose_to_transform(after)
    rotation = Rotation.from_matrix(b[:3,:3] @ a[:3,:3].T).as_rotvec(degrees=True)
    return np.r_[1000*(b[:3,3]-a[:3,3]), rotation]

def start_pipeline(c, side):
    info = c.get_robot_info()
    if info["robot_ip"] != ARMS[side][1] or info["joint_num"] != 7:
        raise ValueError("机械臂地址或轴数不匹配")
    tool, limits = c.get_tool_info(), c.get_joint_position_limits()
    cfg = arm_config("", 7, info["type"], tool["end_pos"], np.zeros(6), np.zeros(6),
                     .03, .15, robot_ip=info["robot_ip"], joint_position_lower_limits=limits["ik_lower"],
                     joint_position_upper_limits=limits["ik_upper"], joint_coupling_limit=limits.get("coupling"))
    pipe = build_pico_arm_pipeline(arms=[cfg], control_period=DT)
    return pipe, limits, pose_to_transform(np.array(tool["end_pos"]))

def trajectory(c, session, axis, step, continuous, state):
    pipe, limits, tcp = session
    rt = pipe.runtimes[0]
    solver = rt.ik_solver
    start = np.array(state["joint_pos_real"])
    if rt.cart_pos_flan_in_base is None:
        solver.reset(start)
        rt.cart_pos_flan_in_base = solver.get_solved_pose()
    rt.session_start_pos_flan_in_base = None
    rt.session_start_ori_flan_in_base = None
    initial = transform_to_pose(pose_to_transform(rt.cart_pos_flan_in_base) @ tcp)
    offset = pose_to_transform(initial)[:3,:3] @ tcp[:3,:3].T @ tcp[:3,3]
    q = start
    j = 0
    distance = 0.
    # Pico measures the entire displacement from the beginning of a gesture.
    while continuous or j <= 24:
        u = j / 24
        delta = np.zeros(6)
        if continuous:
            distance += step * 2 * DT * min(j/12, 1)
        else:
            distance = step * u*u*(3-2*u)
        delta[axis] = distance * (0.001 if axis < 3 else np.pi/180)
        if axis >= 3:
            # Correct Pico's first-order lever-arm term for accumulated rotation.
            delta[:3] = offset - Rotation.from_rotvec(delta[3:]).apply(offset) + np.cross(delta[3:],offset)
        action = dict(zip(("target_"+a for a in ("x","y","z","wx","wy","wz")), delta.tolist()))
        action.update(posture_active=True, gripper_trigger=1.)
        if j:
            state = c.get_state(FIELDS)
        if not np.max(abs(q-state["joint_pos_real"])) < np.deg2rad(1.5):
            raise RuntimeError("关节跟踪偏差过大")
        obs = dict(psi=state["psi"], gripper_pos=state["gripper_pos"][0])
        obs.update({f"cart_pos{i}": v for i,v in enumerate(state["cart_pos_real"])})
        obs.update({f"joint_pos{i}": v for i,v in enumerate(state["joint_pos_real"])})
        tr = {K.ACTION: action, K.OBSERVATION: obs.copy()}
        for processor in pipe.steps:
            tr = processor(tr)
        target = np.array([tr[K.ACTION][f"joint_pos{i}"] for i in range(7)])
        if not (np.all(target >= limits["safe_lower"]) and np.all(target <= limits["safe_upper"])
                and np.max(abs(target-q)) < np.deg2rad(.65) and (continuous or np.max(abs(target-start)) < np.deg2rad(4))):
            raise ValueError("目标超出关节步长或限位")
        if j and np.max(abs(target-q)) < 1e-10:
            raise ValueError("IK 保持原位，已取消该步")
        final = transform_to_pose(pose_to_transform(solver.get_solved_pose()) @ tcp)
        error = displacement(initial, final)
        error[axis] -= distance
        if not (np.linalg.norm(error[:3]) < .08 and np.linalg.norm(error[3:]) < .025):
            raise ValueError("IK 末端误差超限")
        yield target, distance
        q = target
        j += 1

def execute(c, session, axis, step, check, held=None):
    state = c.get_state(FIELDS)
    before = state["cart_pos_real"]
    track = trajectory(c,session,axis,step,held is not None,state)
    last = None
    deadline = time.monotonic()+1.5
    while held is None or held():
        frame = next(track, None)
        if frame is None:
            break
        target, distance = frame
        check()
        if last is None:
            current = c.get_state(["joint_pos_real"])["joint_pos_real"]
            drift = abs(target-current)
            j = int(np.argmax(drift))
            if not drift[j] < TRACK_TOL:
                raise RuntimeError(f"起点 J{j+1} 偏移 {np.degrees(drift[j]):.4f}°，已取消运动")
        if held and not held():
            # Release during IK discards the unsent frame.
            rt = session[0].runtimes[0]
            rt.ik_solver.reset(last if last is not None else np.array(state["joint_pos_real"]))
            rt.cart_pos_flan_in_base = rt.ik_solver.get_solved_pose()
            break
        tick = time.monotonic()
        if last is not None and tick - previous > .15:
            raise RuntimeError("轨迹更新超时")
        previous = tick
        if not held and tick > deadline:
            raise RuntimeError("轨迹执行超时")
        check()
        fb = c.send_action_and_get_state(action_type="joint_pos", action_value=target,
            quantities=["joint_pos_real"], interpolate_time=DT)
        if not np.max(abs(target-fb["joint_pos_real"])) < np.deg2rad(1.5):
            raise RuntimeError("关节跟踪偏差过大")
        last, requested = target, distance
        time.sleep(max(0, tick + DT - time.monotonic()))

    if last is None:
        return 0., np.zeros(6)
    # Flush the delayed point once. The SDK holds the final target between gestures.
    check()
    c.set_target_joint_pos(last,DT)
    for tick in range(26):
        check()
        state = c.get_state(["joint_pos_real","cart_pos_real"])
        if tick >= 12 and np.max(abs(last-state["joint_pos_real"])) < TRACK_TOL:
            return requested, displacement(before,state["cart_pos_real"])
        time.sleep(DT)
    error = np.rad2deg(abs(last-state["joint_pos_real"]))
    j = int(np.argmax(error))
    raise RuntimeError(f"终点跟踪 · J{j+1} 偏差 {error[j]:.4f}°")

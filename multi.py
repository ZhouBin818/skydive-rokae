"""将基座系末端增量送入 W4C1C1 原生 Pico 遥操作流程。"""
import time
import math
from collections import deque
from pathlib import Path
import numpy as np
import yaml
from arm import K
from lerobot_teleoperator_rokae.devices.pico import pipeline
from lerobot_teleoperator_rokae.devices.pico.pico import Pico, PicoConfig
from lerobot_teleoperator_rokae.teleop_common.config import arm_config
from rokae_python_wrapper.rokae_kinematics.transform_utils import compute_base_ref_transform

CONFIG = Path(pipeline.__file__).resolve().parents[5] / "config/teleoperate/dual_pico_real_w4c1c1.local.yaml"

def feedback(frame):
    if not frame or not 0 <= time.monotonic()-frame["stamp"] < .15:
        raise RuntimeError("控制柜反馈已过期")
    q,tcp = np.asarray(frame["q"],dtype=float),np.asarray(frame["tcp"],dtype=float)
    if q.shape!=(7,) or tcp.shape!=(6,) or not np.isfinite(q).all() or not np.isfinite(tcp).all():
        raise RuntimeError("控制柜反馈无效")
    return q,tcp

class PicoInput:
    def __init__(self,c,side):
        config = yaml.safe_load(CONFIG.read_text())
        teleop = config["teleop"]
        if teleop.pop("type")!="pico" or config["robot"][side+"_control_mode"]!="joint_position":
            raise ValueError("遥操作配置与 Pico 关节位置模式不符")
        cfg = PicoConfig(**teleop,xr_client=self)
        self.device = Pico(cfg)
        self.state = self.device.arm_states[side+"_arm"]
        self.prefix = side+"_"
        self.period = 1.0/config["fps"]
        self.steps = deque()
        self.linear = cfg.trans_max_vel*cfg.xyz_scale_factor
        self.angular = cfg.rot_max_vel*cfg.rot_scale_factor

        info = c.get_robot_info()
        tool = c.get_tool_info()
        base = c.get_base_frame()
        limits = c.get_joint_position_limits()
        self.arm = arm_config(self.prefix,info["joint_num"],info["type"],tool["end_pos"],tool["ref_pos"],
            base,cfg.trans_max_vel,cfg.rot_max_vel,robot_ip=info["robot_ip"],
            joint_position_lower_limits=limits["ik_lower"],joint_position_upper_limits=limits["ik_upper"],
            joint_coupling_limit=limits.get("coupling"))
        self.pipe = pipeline.build_pico_arm_pipeline(arms=[self.arm],control_period=self.period,
            trigger_reverse=cfg.trigger_reverse,trigger_threshold=cfg.trigger_threshold,
            close_position=cfg.close_position,open_position=cfg.open_position)
        _,ref_to_base = compute_base_ref_transform(self.arm.tool_ref_pos,self.arm.base_frame_in_world)
        self.base_to_ref = ref_to_base.T

    def submit(self,delta):
        # 单击增量按 Pico 的控制周期分帧，依次执行。
        duration = max(np.linalg.norm(delta[:3])/self.linear,np.linalg.norm(delta[3:])/self.angular)
        count = max(1,math.ceil(duration/self.period))
        self.steps.append((delta/count,count))

    def next_delta(self):
        if not self.steps:
            return np.zeros(6)
        delta,count = self.steps[0]
        if count==1:
            self.steps.popleft()
        else:
            self.steps[0] = delta,count-1
        return delta

    def sample(self,delta):
        # 基座系末端增量（m、rad）从 Pico 手柄增益之后进入原生滤波器。
        self.state.was_active = bool(delta.any())
        self.state.integrate_raw_step(self.base_to_ref @ delta[:3],self.base_to_ref @ delta[3:])
        self.state.update_current_delta_from_raw()
        return self.device.get_action()

    def target(self,delta,q,tcp):
        obs = {self.prefix+f"joint_pos{i}":x for i,x in enumerate(q)}
        obs.update({self.prefix+f"cart_pos{i}":x for i,x in enumerate(tcp)})
        transition = {K.ACTION:self.sample(delta),K.OBSERVATION:obs}
        for process in self.pipe.steps:
            transition = process(transition)
        return np.array([transition[K.ACTION][self.prefix+f"joint_pos{i}"] for i in range(self.arm.joint_num)])

def run_motion(c,pico,control,check):
    # 驱动的单点插值按毫秒取整，空闲时等待下一次输入或停止通知。
    interval = round(pico.period,3)
    last = None
    while True:
        with control:
            while last is None and not pico.steps:
                check()
                control.wait()
            check()
            delta = pico.next_delta()
        tick = time.monotonic()
        if delta.any() or pico.state.was_active or pico.state.filter_settling:
            frame = c.get_state(["tracking_frame"])["tracking_frame"]
            q,tcp = feedback(frame)
            target = pico.target(delta,q,tcp)
            if not np.isfinite(target).all():
                raise RuntimeError("Pico 关节目标无效")
            if time.monotonic()-frame["stamp"]>=.15:
                raise RuntimeError("控制柜反馈已过期")
            last = target
        elif last is not None:
            # 关节插值队列需要一个后继点来提交末点。
            target,last = last,None
        else:
            continue
        check()
        c.send_action_and_get_state(action_type="joint_pos",action_value=target,
            quantities=["joint_pos_real"],interpolate_time=pico.period)
        time.sleep(max(0,tick+interval-time.monotonic()))

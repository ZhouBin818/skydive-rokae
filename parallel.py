"""Local kinematics preview. Only URDF models and simulated joint states are used."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from rokae_python_wrapper.rokae_kinematics.pink_ik_solver import Pink7AxisIkSolver
from rokae_python_wrapper.rokae_kinematics.transform_utils import pose_to_transform

HOME = [[-53.634,34.361,-7.299,118.787,23.746,-25.548,-10.118],
        [45.094,24.658,9.823,108.965,-16.557,.127,-.012]]
TOOL = np.eye(4)
TOOL[2,3] = .174
HOST = "127.0.0.1:8771"

class Model:
    def __init__(self, side, home):
        self.solver = Pink7AxisIkSolver(f"AR5-5_0.7{side}-W4C1C1")
        self.home = np.radians(home)
        self.reset()

    def pose(self):
        return pose_to_transform(self.solver.get_solved_pose()) @ TOOL

    def reset(self):
        self.q = self.home.copy()
        self.solver.reset(self.q)
        self.origin = self.pose()
        self.target = self.origin.copy()

    def advance(self, delta, dt):
        if np.any(delta) or np.max(abs(self.pose()-self.target)) > 1e-6:
            self.target[:3,3] += delta[:3] / 1000
            turn = Rotation.from_rotvec(delta[3:],degrees=True).as_matrix()
            self.target[:3,:3] = turn @ self.target[:3,:3]
            flange = self.target @ np.linalg.inv(TOOL)
            q, ok = self.solver.solve(flange,self.q,dt,posture_active=True)
            if not ok:
                self.target = self.pose()
                raise ValueError("IK 求解失败")
            self.q = np.asarray(q)
        pose = self.pose()
        trans = (pose[:3,3]-self.origin[:3,3])*1000
        rot = Rotation.from_matrix(pose[:3,:3] @ self.origin[:3,:3].T).as_rotvec(degrees=True)
        err = np.linalg.norm(pose[:3,3]-self.target[:3,3])*1000
        angle = Rotation.from_matrix(pose[:3,:3] @ self.target[:3,:3].T).magnitude()
        if err > .1 or np.degrees(angle) > .05:
            self.target = pose
            raise ValueError("目标超出模型跟踪范围，请复位模拟")
        goal = (self.target[:3,3]-self.origin[:3,3])*1000
        turn = Rotation.from_matrix(self.target[:3,:3] @ self.origin[:3,:3].T).as_rotvec(degrees=True)
        return dict(pose=np.r_[trans,rot].tolist(),joints=np.degrees(self.q).tolist(),
                    target=np.r_[goal,turn].tolist(),mm=float(err),deg=float(np.degrees(angle)))

class Preview(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self,data,kind):
        self.send_response(200)
        self.send_header("Content-Type",kind)
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path!="/" or self.headers.get("Host")!=HOST:
            return self.send_error(404)
        self.reply(Path(__file__).with_suffix(".html").read_bytes(),"text/html; charset=utf-8")

    def do_POST(self):
        if self.path!="/simulate" or self.headers.get("Origin")!="http://"+HOST:
            return self.send_error(403)
        try:
            d=json.loads(self.rfile.read(min(int(self.headers["Content-Length"]),1024)))
            delta=np.asarray(d["delta"],dtype=float).reshape(2,6)
            dt=float(d["dt"])
            if not .001<=dt<=.06 or not np.all(np.isfinite(delta)) or np.max(abs(delta))>.61:
                raise ValueError("模拟输入超限")
            if d.get("reset"):
                for m in models:
                    m.reset()
            result=[m.advance(v,dt) for m,v in zip(models,delta)]
        except (KeyError,TypeError,ValueError) as e:
            result={"error":str(e)}
        self.reply(json.dumps(result).encode(),"application/json")

if __name__=="__main__":
    models=[Model(side,q) for side,q in zip("LR",HOME)]
    HTTPServer(("127.0.0.1",8771),Preview).serve_forever()

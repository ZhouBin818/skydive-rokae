import threading, json, time, secrets
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.request import urlopen

from arm import ARMS, FIELDS, client, execute, np, check_stationary, start_pipeline
now = time.monotonic
frames = {}
errors = {}
origin = "http://127.0.0.1:8770"

def camera(name):
    last = None
    while True:
        try:
            with urlopen("http://127.0.0.1:8767/frame/"+name,timeout=.6) as r:
                seq = r.headers["X-Frame-Seq"]
                if seq != last:
                    frames[name] = now(),r.read()
                    last = seq
                    errors.pop(name,None)
            time.sleep(.08)
        except Exception as e:
            errors[name] = str(e)
            time.sleep(.4)

def fresh(name):
    return now()-frames.get(name,(-10,None))[0] < .65

class Rejected(ValueError):
    pass

class Channel:
    def __init__(self,side):
        self.side=side
        self.lock=threading.Lock()
        self.control=threading.Condition()
        self.owned=False
        self.heartbeat=self.pulse=0
        self.error=""
        self.cancel()

    def cancel(self):
        with self.control:
            self.running=False
            self.gesture=None
            self.epoch=secrets.token_hex(12)
            self.control.notify_all()

    def close(self):
        self.pipeline=None
        if not self.owned:
            return ""
        try:
            with client(self.side) as c:
                c.stop_realtime_loop()
            self.owned=False
            return ""
        except Exception as e:
            self.error=f"停止确认失败 · {e}"
            return self.error

    def start(self,d,build_pipeline=None):
        if self.running or self.owned or self.epoch!=d.get("epoch"):
            raise Rejected("请先停止或刷新状态")
        if build_pipeline is None and not 0<=now()-d["stamp"]<1.5:
            raise Rejected("请先停止或刷新状态")
        with client(self.side) as c:
            info=c.get_robot_info()
            status=c.get_controller_status()
            if status.get("motion_error") is not False or status["power_state"]["value"]!="PowerState.on":
                raise Rejected("请检查控制柜报警和上电状态")
            if info["robot_ip"]!=ARMS[self.side][1] or info["joint_num"]!=7 or c.is_in_realtime_loop():
                raise Rejected("控制器身份不符或已被占用")
            if build_pipeline is None:
                if not fresh("head") or not fresh(self.side+"_wrist"):
                    raise Rejected("等待头部和对应腕部相机恢复")
                self.pipeline=start_pipeline(c,self.side)
                check_stationary(c)
            else:
                self.pipeline=build_pipeline(c,self.side)
            if self.epoch!=d["epoch"]:
                raise Rejected("启动已取消")
            self.owned=True
            c.start_realtime_loop("joint_position","joint_pos")
            if not c.is_in_realtime_loop():
                raise RuntimeError("实时循环启动失败")
        with self.control:
            if d["epoch"]!=self.epoch:
                raise RuntimeError("启动已取消")
            self.epoch=secrets.token_hex(12)
            self.heartbeat=now()
            self.running=True
            self.error=""
            return {"epoch":self.epoch}

channels={side:Channel(side) for side in ARMS}

def halt(targets):
    for ch in targets:
        ch.cancel()
    issues=[]
    for ch in targets:
        with ch.lock:
            issue=ch.close()
            if issue:
                issues.append(ch.side+" "+issue)
    return " / ".join(issues)

def watchdog():
    while True:
        time.sleep(.1)
        for ch in channels.values():
            if ch.running and now()-ch.heartbeat>1.5:
                ch.error="页面反馈中断，控制已停止"
                halt([ch])

def command(ch,d):
    side,axis = d["side"],d["axis"]

    def check():
        if not ch.running or ch.epoch != d["epoch"] or d.get("live") is not True:
            raise Rejected("启动状态已变化，请检查当前页面")
        if not all(fresh(n) for n in ("head",side+"_wrist")):
            raise ValueError("请检查头部和当前腕部画面")

    def ready():
        check()
        if not 0 <= now()-d["stamp"] < 1.5:
            raise Rejected("反馈已过期，本次指令已取消，请等待反馈刷新")

    ready()
    with client(side) as c:
        if c.get_robot_info()["robot_ip"]!=ARMS[side][1] or not ch.owned or not c.is_in_realtime_loop():
            raise ValueError("请检查控制器与实时循环")
        if axis in ("open","close"):
            ready()
            (c.open_gripper if axis=="open" else c.close_gripper)()
            return "张开夹爪" if axis=="open" else "闭合夹爪"
        step=d["step"]
        if type(axis)!=int or axis not in range(6) or abs(step) not in ((.5,1,2,5) if axis<3 else (.1,.5,1)):
            raise Rejected("步长超出范围")
        ready()
        token=d.get("gesture")
        def held():
            return ch.gesture==token and now()-ch.pulse<.25

        if token:
            ch.gesture=token
            ch.pulse=0
            # Only a subsequent pointer heartbeat can initiate movement.
            for _ in range(25):
                check()
                if held() or ch.gesture!=token:
                    break
                time.sleep(.01)
        try:
            step, measured = execute(c,ch.pipeline,axis,step,check,held if token else None)
        finally:
            ch.gesture=None
        name = ("X","Y","Z","Rx","Ry","Rz")[axis]
        unit = "mm" if axis < 3 else "°"
        if step == 0:
            return "按住时间过短，未产生位移"
        result = f"{name} 目标 {step:+g} {unit}，实测 {measured[axis]:+.3f} {unit}"
        residual = measured.copy()
        residual[axis] -= step
        if not (np.linalg.norm(residual[:3]) < .15 and np.linalg.norm(residual[3:]) < .05):
            raise ValueError(result + f" · 末端误差 {np.linalg.norm(residual[:3]):.3f} mm / {np.linalg.norm(residual[3:]):.3f}°")
        return result

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self,obj,kind="application/json",code=200):
        data = obj if isinstance(obj,bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type",kind)
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host")!="127.0.0.1:8770":
            return self.send_error(403)
        path = self.path.split("?")[0]
        if path=="/":
            return self.reply(Path(__file__).with_name("index.html").read_bytes(),"text/html; charset=utf-8")
        name = path[1:]
        if name in ("head","left_wrist","right_wrist") and fresh(name):
            return self.reply(frames[name][1],"image/jpeg")
        if name in ARMS:
            ch=channels[name]
            current=ch.epoch
            try:
                with client(name) as c:
                    state=c.get_state(FIELDS)
                    state["live_joints"]=False
                    if not ch.running and not ch.owned and ch.lock.acquire(False):
                        try:
                            if not ch.owned and not c.is_in_realtime_loop():
                                state["joint_pos_real"]=c.get_state(["joint_pos_live"])["joint_pos_live"]
                                state["live_joints"]=True
                        finally:
                            ch.lock.release()
                    if ch.running and not c.is_in_realtime_loop():
                        raise RuntimeError("实时循环已退出")
            except Exception as e:
                if ch.running and current==ch.epoch:
                    ch.error=str(e)
                    halt(list(channels.values()))
                return self.reply(dict(error=str(e),last_error=ch.error),code=503)
            if ch.running and self.headers.get("X-Session")==ch.epoch:
                ch.heartbeat=now()
            return self.reply(dict(state,epoch=ch.epoch,stamp=now(),running=ch.running,last_error=ch.error,errors=errors.copy()))
        self.send_error(404)

    def do_POST(self):
        if self.headers.get("Origin")!=origin or self.headers.get("Host")!="127.0.0.1:8770" or self.headers.get("Content-Type")!="application/json":
            return self.send_error(403)
        d=json.loads(self.rfile.read(min(1024,int(self.headers["Content-Length"]))))
        ch=channels.get(d.get("side"))
        if self.path=="/stop":
            issue=halt([ch] if ch else list(channels.values()))
            return self.reply({"msg":issue or "控制已停止"})
        if not ch:
            return self.reply({"error":"请刷新页面并选择机械臂"},code=400)
        if self.path in ("/pulse","/release"):
            with ch.control:
                if ch.running and d.get("epoch")==ch.epoch and ch.gesture and ch.gesture==d.get("gesture"):
                    if self.path=="/release":
                        ch.gesture=None
                    elif 0<=now()-d["stamp"]<.6:
                        ch.pulse=now()
            return self.reply({})
        if self.path not in ("/start","/step") or not ch.lock.acquire(False):
            return self.reply({"error":"控制器忙"},code=409)
        fault=False
        try:
            result=ch.start(d) if self.path=="/start" else {"msg":command(ch,d)}
        except Rejected as e:
            result={"error":str(e)}
        except Exception as e:
            ch.cancel()
            fault="hasMotionError" in str(e) or "rtMotion" in str(e)
            issue=ch.close()
            result={"error":f"{e} · {issue or '控制已停止'}"}
        finally:
            ch.lock.release()
        if fault:
            halt(list(channels.values()))
        if "error" in result:
            ch.error=f"{time.strftime('%H:%M:%S')} {result['error']}"
        print(time.strftime("%H:%M:%S"),ch.side,result.get("error") or result.get("msg","启动"),flush=True)
        self.reply(result,code=400 if "error" in result else 200)

if __name__=="__main__":
    server=ThreadingHTTPServer(("127.0.0.1",8770),Handler)
    threading.Thread(target=watchdog,daemon=True).start()
    for name in ("head","left_wrist","right_wrist"):
        threading.Thread(target=camera,args=(name,),daemon=True).start()
    try:
        server.serve_forever()
    finally:
        print(halt(list(channels.values())),flush=True)

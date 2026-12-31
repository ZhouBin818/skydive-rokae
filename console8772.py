import json
import signal
import socket
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
import numpy as np
from server import Handler, channels, halt, Rejected
from arm import client, ARMS
from rokae_python_wrapper.rokae_zmq_client import RokaeZmqClientError
from multi import PicoInput, run_motion

HOST="127.0.0.1:8772"

def worker(ch,epoch):
    def check():
        if not ch.running or ch.epoch!=epoch:
            raise Rejected("控制已停止")

    failed=False
    try:
        check()
        with client(ch.side) as c:
            if c.get_robot_info()["robot_ip"]!=ARMS[ch.side][1] or not c.is_in_realtime_loop():
                raise RuntimeError("实时控制状态异常")
            run_motion(c,ch.pipeline,ch.control,check)
    except Rejected:
        pass
    except Exception as exc:
        failed=True
        ch.error=str(exc)
        for x in channels.values():
            x.cancel()
    finally:
        ch.lock.release()
    if failed:
        halt(list(channels.values()))

def session(ch,d):
    if not ch.running or not ch.owned or ch.epoch!=d.get("epoch"):
        raise Rejected("控制会话已结束")

def update(ch,d):
    delta=np.asarray(d["tcp_delta"],dtype=float)
    if d["mode"]!="step" or delta.shape!=(6,) or not np.isfinite(delta).all():
        raise Rejected("仅接受单步六轴末端增量（m、rad）")
    with ch.control:
        session(ch,d)
        if type(d["seq"])!=int or d["seq"]<=ch.sequence:
            raise Rejected("重复或乱序的末端指令")
        ch.sequence=d["seq"]
        ch.pipeline.submit(delta)
        ch.control.notify()
    return {}

def grip(ch,d):
    if d["axis"] not in ("open","close"):
        raise Rejected("夹爪指令无效")
    with client(ch.side) as c:
        if c.get_robot_info()["robot_ip"]!=ARMS[ch.side][1] or not c.is_in_realtime_loop():
            raise Rejected("实时控制状态异常")
        with ch.control:
            session(ch,d)
            if d["axis"]=="open":
                c.open_gripper()
                return "张开夹爪"
            c.close_gripper()
            return "闭合夹爪"

class Console(Handler):
    def do_GET(self):
        if self.headers.get("Host")!=HOST:
            return self.send_error(403)
        name=self.path.split("?")[0][1:]
        if not name:
            return self.reply(Path(__file__).with_suffix(".html").read_bytes(),"text/html; charset=utf-8")
        if name not in channels:
            return self.send_error(404)
        ch=channels[name]
        with ch.control:
            state=dict(epoch=ch.epoch,running=ch.running,last_error=ch.error,
                       pending=len(ch.pipeline.steps) if ch.running else 0,
                       unconfirmed=ch.owned and not ch.running)
        self.reply(state)

    def do_POST(self):
        if (self.headers.get("Host")!=HOST or self.headers.get("Origin")!="http://"+HOST
                or self.headers.get("Content-Type")!="application/json"):
            return self.send_error(403)
        try:
            d=json.loads(self.rfile.read(min(1024,int(self.headers["Content-Length"]))))
            ch=channels.get(d.get("side"))
            if self.path=="/stop":
                issue=halt([ch] if ch else list(channels.values()))
                return self.reply(dict(msg=issue or "控制已停止"))
            if not ch:
                raise Rejected("请选择机械臂")
            if self.path=="/vector":
                return self.reply(update(ch,d))
            if self.path=="/grip":
                return self.reply(dict(msg=grip(ch,d)))
            if self.path!="/start":
                return self.send_error(404)
            if not ch.lock.acquire(False):
                raise Rejected("控制器忙")
        except (ValueError,KeyError,TypeError) as exc:
            return self.reply(dict(error=str(exc)),code=400)
        except RokaeZmqClientError as exc:
            ch.error=str(exc)
            halt(list(channels.values()))
            return self.reply(dict(error=ch.error),code=503)
        handed_off=False
        try:
            ch.sequence=0
            result=ch.start(d,PicoInput)
            threading.Thread(target=worker,args=(ch,result["epoch"]),daemon=True).start()
            handed_off=True
        except Rejected as exc:
            result=dict(error=str(exc))
        except Exception as exc:
            ch.cancel()
            issue=ch.close()
            ch.error=f"{exc} · {issue or '控制已停止'}"
            result=dict(error=ch.error)
        finally:
            if not handed_off:
                ch.lock.release()
        if "rtMotion" in result.get("error","") or "hasMotionError" in result.get("error",""):
            halt(list(channels.values()))
        self.reply(result,code=400 if "error" in result else 200)

if __name__=="__main__":
    legacy=socket.socket()
    legacy.bind(("127.0.0.1",8770))
    http=ThreadingHTTPServer(("127.0.0.1",8772),Console)
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    try:
        http.serve_forever()
    finally:
        halt(list(channels.values()))
        legacy.close()

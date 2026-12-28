"""Standalone manual/confirmed automatic hand-eye calibration UI."""
import argparse
import json
import signal
from time import monotonic
from pathlib import Path
from threading import Thread

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from http.server import ThreadingHTTPServer

from anyplug_ui import calibration_server
from .calibration_auto import AutoCalibration, AutoCalibrationROS


class AutoSession(calibration_server.CalibrationSession):
    def __init__(self,ros,args,allow_motion=False):
        super().__init__(ros,args)
        self.auto=AutoCalibration(self,allow_motion)

    def status(self):
        result=super().status()
        result['auto']=self.auto.status()
        return result


class CalibrationPageHandler(calibration_server.SessionHandler):
    def do_GET(self):
        if self.path.split('?',1)[0] in ('/','/index.html'):
            data=Path(__file__).with_name('calibration.html').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(data)
        else:super().do_GET()

    def do_POST(self):
        session=self.server.session
        if self.path.startswith('/api/auto/'):
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<=length<=16384:raise ValueError('Request too large')
                payload=json.loads(self.rfile.read(length) or b'{}')
                if not isinstance(payload,dict):raise ValueError('JSON object required')
                action={'/api/auto/plan':session.auto.generate,'/api/auto/execute':session.auto.execute,
                    '/api/auto/stop':lambda _:session.auto.stop()}.get(self.path)
                if action is None:raise ValueError('Unknown auto-calibration operation')
                self.send_json(dict(ok=True,message=action(payload)))
            except (ValueError,TypeError,KeyError,RuntimeError) as error:
                self.send_json(dict(ok=False,message=str(error)))
        elif session.auto.busy:
            self.send_json(dict(ok=False,message='Automatic calibration is active; use its Stop button first.'))
        else:super().do_POST()


def main():
    extra=argparse.ArgumentParser(add_help=False)
    extra.add_argument('--auto-motion',action='store_true')
    flags,remaining=extra.parse_known_args()
    if '-h' in remaining or '--help' in remaining:
        print('Additional option: --auto-motion permits UI-confirmed low-speed automatic sampling; startup never moves the arm.')
    args=calibration_server.parse_args(remaining)
    cv2.setNumThreads(2)
    signal.signal(signal.SIGINT,signal.default_int_handler)
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node=server=session=None
    try:
        node=AutoCalibrationROS(args.arm_model,args.color_topic,args.camera_info_topic,args.image_rectified)
        session=AutoSession(node,args,flags.auto_motion)
        server=ThreadingHTTPServer(('127.0.0.1',args.port),CalibrationPageHandler)
        server.session=session
        Thread(target=server.serve_forever,daemon=True).start()
        print(f'Calibration ready on http://127.0.0.1:{args.port} · {args.arm_model} · {session.directory}',flush=True)
        print('Auto motion enabled after preview confirmation.' if flags.auto_motion else 'Preview/manual mode. Use --auto-motion to allow confirmed automatic sampling.',flush=True)
        rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if session is not None:
            session.auto.shutdown()
            until=monotonic()+.25
            while rclpy.ok() and monotonic()<until:
                rclpy.spin_once(node,timeout_sec=.02)
        if server is not None:server.shutdown();server.server_close()
        if node is not None:node.destroy_node()
        rclpy.try_shutdown()


if __name__=='__main__':main()

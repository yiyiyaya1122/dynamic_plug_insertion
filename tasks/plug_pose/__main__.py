"""Read-only wrist RGB-D metrology. No robot publishers or service clients."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from tasks.tcp_projection.__main__ import load_geometry
from algorithms.vision.plug_pose import estimate, locate, templates, in_base, rigid

ROOT = Path(__file__).resolve().parents[2]/"results"/"plug_pose"
COLORS = [(45,230,190),(255,185,75),(110,180,255)]
NAMES = ["PE","N","L"]


def calibration(path):
    d = json.loads(path.read_text())
    if (d.get("robot_reference_mode")!="flange" or (d.get("acceptance") or {}).get("passed") is not True
            or (d.get("automatic_validation") or {}).get("passed",True) is not True):
        raise ValueError("请选择已验收的法兰手眼标定")
    # Only use the flange-to-camera transform, never an old tool offset.
    return load_geometry(path,[0,0,0])


class Image(W.QLabel):
    def __init__(self, click):
        super().__init__()
        self.click = click
        self.setMinimumSize(400,280)
        self.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Ignored)
        self.setAlignment(C.Qt.AlignCenter)
        self.setStyleSheet("background:#080f16;border-radius:8px")
        self.setText("等待图像")
        self.original = None

    def draw(self, bgr):
        h,w = bgr.shape[:2]
        self.shape = w,h
        self.original = G.QPixmap.fromImage(G.QImage(bgr.data,w,h,bgr.strides[0],G.QImage.Format_BGR888).copy())
        self.resizeEvent(None)

    def resizeEvent(self, event):
        if self.original:
            self.setPixmap(self.original.scaled(self.size(),C.Qt.KeepAspectRatio,C.Qt.SmoothTransformation))

    def mousePressEvent(self, event):
        if self.original:
            pix = self.pixmap()
            x = (event.x()-(self.width()-pix.width())/2)*self.shape[0]/pix.width()
            y = (event.y()-(self.height()-pix.height())/2)*self.shape[1]/pix.height()
            if 0<=x<self.shape[0] and 0<=y<self.shape[1]:
                self.click([round(x,2),round(y,2)])


class Viewer(W.QWidget):
    def __init__(self, geo, feed=None, frame=None):
        super().__init__()
        self.geo,self.feed,self.frame = geo,feed,frame
        self.uv,self.pose,self.saved,self.patch = [],None,None,None
        self.setWindowTitle("AnyPlug  ·  Plug Pose")
        self.resize(1170,790)
        self.setStyleSheet("""
        QWidget {background:#0e161f;color:#deebf5;font:14px 'Noto Sans CJK SC'}
        QPushButton,QLineEdit,QComboBox {background:#1c2b39;border:1px solid #35495c;
            padding:7px;border-radius:5px}
        QPushButton:hover {border-color:#45d7cc} QPushButton#main {background:#087870}
        QLabel#title {font-size:21px;font-weight:bold} QLabel#hint {color:#58dacc}
        QPlainTextEdit {background:#101f2a;border:none;padding:6px;font:13px monospace}
        """)
        root = W.QHBoxLayout(self)
        left,right = W.QVBoxLayout(), W.QVBoxLayout()
        root.addLayout(left, 2)
        root.addLayout(right, 1)
        def label(layout, text, style=""):
            w=W.QLabel(text)
            w.setWordWrap(True)
            w.setObjectName(style)
            layout.addWidget(w)
            return w
        def row(layout):
            box=W.QHBoxLayout()
            layout.addLayout(box)
            return box
        def button(layout,title,action,primary=False):
            b=W.QPushButton(title)
            if primary: b.setObjectName("main")
            b.clicked.connect(lambda: self.attempt(action))
            layout.addWidget(b)
        label(left,"AnyPlug   /   插头位姿验证     ·     只读","title")
        self.image=Image(self.pick)
        left.addWidget(self.image,1)
        controls=row(left)
        if feed:
            button(controls,"采集 12 帧",self.capture,True)
            button(controls,"返回实时",self.resume)
        self.depth=W.QCheckBox("深度图")
        self.depth.toggled.connect(lambda: self.render())
        controls.addWidget(self.depth)
        button(controls,"撤销",self.undo)
        button(controls,"清空",self.clear)
        button(controls,"导出数据",self.export)
        self.notice=label(left,"冻结图像后依次点击 PE、N、L 针尖中心。","hint")
        self.notice.setMinimumHeight(52)
        label(right,"夹持配置","title")
        label(right,geo["frame"]+"  ·  "+geo["parent"]+"  ·  "+geo["calibration_sha256"][:10],"hint")
        self.key=W.QComboBox()
        self.key.setEditable(True)
        self.key.addItems(sorted(p.stem for p in (ROOT/"profiles").glob("*.json")))
        self.key.setPlaceholderText("型号-夹具-档位")
        right.addWidget(self.key)
        label(right,"配置名包含型号、夹具和旋转/直线轴档位。更换夹持后请复测。")
        self.dims=[]
        for title in ("N 到 L 中心距 / mm","PE 横向高度 ± / mm","PE 轴向伸长 / mm"):
            r=row(right)
            r.addWidget(W.QLabel(title))
            box=W.QLineEdit()
            box.setMaximumWidth(105)
            r.addWidget(box)
            self.dims.append(box)
        label(right,"原点为 N/L 针尖中点。+X 为插入方向，+Y 从 N 指向 L，+Z 按右手系。高度沿 Z。")
        r=row(right)
        button(r,"读取配置",self.load)
        button(r,"模板找针",self.match)
        r=row(right)
        button(r,"计算 6D 位姿",self.solve,True)
        button(r,"保存本次夹持",self.save)
        self.base=label(right,"Base · 等待已验证的法兰反馈","hint")
        self.base.setMinimumHeight(44)
        self.report=W.QPlainTextEdit()
        self.report.setReadOnly(True)
        right.addWidget(self.report,1)
        self.key.currentTextChanged.connect(self.invalidate)
        for field in self.dims:
            field.textChanged.connect(self.invalidate)
        self.timer=C.QTimer(self)
        self.timer.timeout.connect(self.preview)
        self.timer.start(250)
        self.render()

    def attempt(self, action):
        try:
            action()
        except Exception as exc:
            self.notice.setText("未完成 · "+str(exc))

    def invalidate(self):
        self.saved=self.patch=self.pose=None
        self.report.clear()
        self.render()

    def preview(self):
        profile=self.pose or self.saved
        T=self.feed.flange() if self.feed and profile else None
        if T is None:
            self.base.setText("Base · 未载入位姿或无有效 Tool 0 反馈")
        else:
            B=in_base(T,profile)
            rpy=Rotation.from_matrix(B[:3,:3]).as_euler("xyz",degrees=True)
            source="本次" if self.pose else "缓存"
            self.base.setText("Base / "+source+"  mm  %.2f  %.2f  %.2f\nRPY °  %.2f  %.2f  %.2f"%tuple(np.r_[B[:3,3]*1000,rpy]))
        if self.frame is None:
            self.attempt(lambda: self.render(self.feed.read()))

    def capture(self):
        self.frame=self.feed.read(12)
        self.clear()
        self.notice.setText("已冻结 12 帧 · 依次点选 PE、N、L。左右身份请按插头实际接线确认。")

    def resume(self):
        self.frame=None
        self.clear()

    def pick(self, point):
        if self.frame is None or len(self.uv)>=3:
            return
        self.uv.append(point)
        self.report.clear()
        self.pose=None
        self.render()
        self.notice.setText("已选 "+str(self.uv)+"  "+("请核对后计算" if len(self.uv)==3 else "下一点 "+NAMES[len(self.uv)]))

    def clear(self):
        self.uv=[]
        self.pose=None
        self.report.clear()
        self.render()

    def undo(self):
        self.uv=self.uv[:-1]
        self.pose=None
        self.report.clear()
        self.render()

    def path(self):
        key=self.key.currentText().strip()
        if not re.fullmatch(r"[\w-]{1,80}",key):
            raise ValueError("请填写型号-夹具-档位，仅使用文字、数字、下划线和短横线")
        return ROOT/"profiles"/(key+".json")

    def load(self):
        d=json.loads(self.path().read_text())
        if d["calibration"]!=self.geo["calibration_sha256"]:
            raise ValueError("手眼标定已变化，禁止复用")
        rigid(d["T_flange_plug"])
        for field,value in zip(self.dims,d["dims_mm"]):
            field.setText(str(value))
        self.clear()
        self.saved=d
        self.patch=np.array(d["patches"],np.uint8)
        self.display(d,"历史夹持 · 未复测")
        self.notice.setText("空心圈为历史投影。冻结新画面并复测以检查滑移。")
        self.render()

    def match(self):
        if self.saved is None or self.frame is None:
            raise ValueError("请先读取配置并冻结画面")
        self.clear()
        self.uv=locate(self.frame["rgb"],self.saved["uv"],self.patch).tolist()
        self.notice.setText("自动候选 · 请核对 PE、N、L 后计算")
        self.render()

    def solve(self):
        self.pose=None
        self.report.clear()
        self.render()
        if self.frame is None or "depth" not in self.frame:
            raise ValueError("缺少冻结的对齐深度，不生成位姿")
        dims=[float(w.text()) for w in self.dims]
        self.pose=estimate(self.frame,self.uv,dims,self.geo["transform"])
        self.display(self.pose,"本次测量 · 未保存")
        self.notice.setText("几何拟合通过 · 检查针序、轴向、投影和独立实测结果。")
        self.render()

    def display(self,d,title):
        lines=[title]
        for k,name in (("T_flange_plug","法兰"),("T_camera_plug","相机")):
            T=rigid(d[k])
            fmt=lambda v:"  ".join(f"{n:.2f}" for n in v)
            lines.extend([name+"  XYZ mm   "+fmt(T[:3,3]*1000),
                          "RPY °   "+fmt(Rotation.from_matrix(T[:3,:3]).as_euler("xyz",degrees=True))])
        lines.append("PE / 法兰 mm  "+fmt(d["tip_flange_mm"][0]))
        lines.append("最大重投影 %.2f px   间距差 %.2f mm"%(d["max_reprojection_px"],d["max_distance_error_mm"]))
        for s in d["depth_stats"]:
            lines.append("%s  %.2f ± %.2f mm   %.0f%%"%(s["pin"],s["z_mm"],s["std_mm"],100*s["valid"]))
        if self.saved and d is not self.saved:
            delta=np.linalg.inv(rigid(self.saved["T_flange_plug"]))@rigid(d["T_flange_plug"])
            lines.append("与缓存差异 %.2f mm / %.2f°"%(np.linalg.norm(delta[:3,3])*1000,
                         np.degrees(Rotation.from_matrix(delta[:3,:3]).magnitude())))
        self.report.setPlainText("\n".join(lines))

    def save(self):
        if not self.pose:
            raise ValueError("只允许保存新测量")
        p=self.path()
        if W.QMessageBox.question(self,"确认夹持配置",("覆盖 " if p.exists() else "保存 ")+p.stem+"？请确认针序与夹持一致。")!=W.QMessageBox.Yes:
            return
        p.parent.mkdir(parents=True,exist_ok=True)
        d=dict(self.pose,profile=p.stem,created=datetime.now().isoformat(),
               patches=templates(self.frame["rgb"],self.uv).tolist())
        tmp=p.with_suffix(".tmp")
        tmp.write_text(json.dumps(d,indent=2,allow_nan=False))
        tmp.replace(p)
        self.saved=d
        self.patch=np.array(d["patches"],np.uint8)
        if self.key.findText(p.stem)<0:
            self.key.addItem(p.stem)
        self.notice.setText("已保存 "+str(p))
        self.display(d,"已保存 · "+p.stem)

    def export(self):
        if self.frame is None:
            raise ValueError("请先冻结画面")
        p=ROOT/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        p.mkdir(parents=True)
        np.savez_compressed(p/"frames.npz",**self.frame)
        cv2.imwrite(str(p/"rgb.png"),self.frame["rgb"])
        (p/"result.json").write_text(json.dumps(dict(uv=self.uv,pose=self.pose),indent=2,allow_nan=False))
        self.notice.setText("已导出 "+str(p))

    def render(self, frame=None):
        f=self.frame if frame is None else frame
        if f is None: return
        im=f["rgb"].copy()
        if self.depth.isChecked() and "depth" in f:
            z=f["depth"][-1]
            im=cv2.applyColorMap(np.clip((400-z)*.7,0,255).astype("uint8"),cv2.COLORMAP_TURBO)
            im[~np.isfinite(z)|(z<=0)]=0
        if self.saved:
            for p in self.saved["uv"]:
                cv2.circle(im,tuple(np.rint(p).astype(int)),7,(250,220,120),1)
        if self.pose:
            T=rigid(self.pose["T_camera_plug"])
            cv2.drawFrameAxes(im,f["K"],f["D"],cv2.Rodrigues(T[:3,:3])[0],T[:3,3].copy(),.012,2)
        for name,p,c in zip(NAMES,self.uv,COLORS):
            x,y=np.rint(p).astype(int)
            cv2.drawMarker(im,(x,y),c,cv2.MARKER_CROSS,10,1)
            cv2.putText(im,name,(x+5,y-6),cv2.FONT_HERSHEY_SIMPLEX,.45,c,1,cv2.LINE_AA)
        self.image.draw(im)
        if frame is not None:
            self.notice.setText("实时预览 · 夹持稳定后采集，不发送运动指令")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--handeye",required=True,type=Path)
    parser.add_argument("--replay",type=Path)
    args=parser.parse_args()
    geo=calibration(args.handeye)
    app=W.QApplication(sys.argv[:1])
    feed=frame=None
    if args.replay:
        with np.load(args.replay,allow_pickle=False) as data:
            frame=dict(data)
        if str(frame["calibration"])!=geo["calibration_sha256"]:
            parser.error("回放与当前手眼标定不一致")
    else:
        from .feed import Feed
        feed=Feed(geo)
    try:
        viewer=Viewer(geo,feed,frame)
        viewer.show()
        app.exec_()
    finally:
        if feed: feed.close()


if __name__=="__main__":
    main()

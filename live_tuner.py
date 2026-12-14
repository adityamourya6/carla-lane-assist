"""
live_tuner.py  —  Live ROI + Threshold Tuner
=============================================
Run WHILE driving in CARLA. Reads live frames from a shared frame file
OR can be imported and called directly from carla_main.py.

CONTROLS (tuner window must be focused):
  ROI adjustment:
    Q W E R   = move top-left corner    (Q=up, W=down, E=left, R=right)
    A S D F   = move bot-left corner    (A=up, S=down, D=left, F=right)
    U I O P   = move top-right corner   (U=up, I=down, O=left, P=right)
    J K L ;   = move bot-right corner   (J=up, K=down, L=left, ;=right)

  Threshold sliders (shown in window, also keyboard):
    1/2  = L-threshold  down/up    (brightness of lane markings)
    3/4  = Sobel thresh down/up    (edge sensitivity)
    5/6  = Sigma mult   down/up    (relative threshold multiplier)
    ( / )  = CLR Conf     down/up    (CLRNet confidence threshold)

  Other:
    SPACE = freeze/unfreeze frame (freeze to adjust ROI precisely)
    ENTER = save ROI + thresholds to roi_config_hood.py and reload detector
    Z     = reset ROI to current detector default
    ESC   = close tuner
"""
import cv2
import numpy as np
import os
import time

STEP = 5   # pixels per keypress

class LiveTuner:

    def __init__(self, img_w=800, img_h=600, config_path='roi_config_hood.py',
                 detector=None, shared_frame=None, frame_lock=None):
        self.W = img_w
        self.H = img_h
        self.config_path = config_path
        self.detector    = detector      # optional: detector instance to reload
        self.shared_frame = shared_frame # list[frame] or None
        self.frame_lock   = frame_lock

        # Threshold params - default
        self.sobel_thresh = 15
        self.sigma_mult   = 1.1
        self.adapt_block  = 71
        self.adapt_C      = -6
        self.gate_sigma   = 0.7
        self.clr_conf_thresh = 0.25

        # Current ROI — 4 corners: TL, BL, BR, TR
        self.roi = self._load_settings()

        self._frozen     = False
        self._frozen_frame = None
        self._running    = True
        self._win        = "Live Tuner  [ENTER=save  SPACE=freeze  ESC=close]"

    def _load_settings(self):
        path = self.config_path
        ns = {}
        if os.path.exists(path):
            try:
                with open(path) as f: exec(f.read(), ns)
                self.sobel_thresh = ns.get('SOBEL_THRESH', self.sobel_thresh)
                self.sigma_mult   = ns.get('SIGMA_MULT',   self.sigma_mult)
                self.adapt_block  = ns.get('ADAPT_BLOCK',  self.adapt_block)
                self.adapt_C      = ns.get('ADAPT_C',      self.adapt_C)
                self.gate_sigma   = ns.get('GATE_SIGMA',   self.gate_sigma)
                self.clr_conf_thresh = ns.get('CLR_CONF_THRESH', self.clr_conf_thresh)
                
                pts = ns.get('ROI_POINTS')
                iw  = ns.get('IMG_W', self.W)
                ih  = ns.get('IMG_H', self.H)
                if pts and len(pts) == 4:
                    sx = self.W / iw; sy = self.H / ih
                    return [[int(p[0]*sx), int(p[1]*sy)] for p in pts]
            except Exception as e:
                print(f"[TUNER] Error loading settings: {e}")

        # Default tuned ROI for hood cam
        w, h = self.W, self.H
        return [
            [int(0.363*w), int(0.358*h)],   # TL
            [int(0.075*w), int(0.675*h)],   # BL
            [int(0.925*w), int(0.675*h)],   # BR
            [int(0.638*w), int(0.358*h)],   # TR
        ]

    def _get_frame(self):
        if self._frozen and self._frozen_frame is not None:
            return self._frozen_frame.copy()
        if self.shared_frame is not None:
            if self.frame_lock:
                with self.frame_lock:
                    f = self.shared_frame[0] if self.shared_frame[0] is not None else None
            else:
                f = self.shared_frame[0]
            if f is not None: return f.copy()
        p = 'data/latest_frame.png'
        if os.path.exists(p):
            return cv2.imread(p)
        return np.zeros((self.H, self.W, 3), np.uint8)

    def _apply_mask(self, frame):
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        l_ch, s_ch = hls[:,:,1], hls[:,:,2]
        l_eq = clahe.apply(l_ch)

        roi_pts  = np.array(self.roi, np.int32)
        roi_mask = np.zeros((self.H, self.W), np.uint8)
        cv2.fillPoly(roi_mask, [roi_pts], 255)
        valid_l = l_eq[roi_mask > 0]
        if len(valid_l) > 100:
            sm, ss = float(valid_l.mean()), float(valid_l.std())
            rel = int(np.clip(sm + self.sigma_mult * ss, 150, 230))
        else:
            sm, ss, rel = 150.0, 20.0, 172

        _, l_rel = cv2.threshold(l_eq, rel, 255, cv2.THRESH_BINARY)
        l_blur = cv2.GaussianBlur(l_eq,(3,3),0)
        l_adap = cv2.adaptiveThreshold(l_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, self.adapt_block, self.adapt_C)
        _, gate = cv2.threshold(l_eq, int(sm + self.gate_sigma*ss), 255, cv2.THRESH_BINARY)
        l_adap_g = cv2.bitwise_and(l_adap, gate)

        sx = np.absolute(cv2.Sobel(l_blur.astype(np.float32), cv2.CV_32F, 1, 0, 3))
        sx_u8 = np.uint8(255*sx/sx.max()) if sx.max()>0 else np.zeros_like(l_ch)
        _, sobel_bin = cv2.threshold(sx_u8, self.sobel_thresh, 255, cv2.THRESH_BINARY)
        _, s_bin     = cv2.threshold(s_ch,  60,                255, cv2.THRESH_BINARY)

        combined = cv2.bitwise_or(l_rel, cv2.bitwise_or(l_adap_g,
                   cv2.bitwise_or(sobel_bin, s_bin)))
        combined = cv2.bitwise_and(combined, roi_mask)
        k = cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k)
        return combined, rel

    def _draw_overlay(self, frame, mask, rel_thresh):
        H, W = self.H, self.W
        vis = frame.copy()
        mask_color = np.zeros_like(vis)
        mask_color[mask > 0] = (0, 255, 100)
        cv2.addWeighted(mask_color, 0.4, vis, 0.6, 0, vis)
        pts = np.array(self.roi, np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 255), 2)
        labels = ['TL','BL','BR','TR']
        colors = [(0,200,255),(0,255,0),(255,100,0),(255,0,200)]
        for i,(p,lbl,col) in enumerate(zip(self.roi, labels, colors)):
            cv2.circle(vis, tuple(p), 8, col, -1)
            cv2.putText(vis, lbl, (p[0]+10, p[1]-6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        panel_y = H - 95
        cv2.rectangle(vis, (0, panel_y), (W, H), (20,20,20), -1)
        def _bar(x, y, val, vmin, vmax, label, col):
            bw = 140; bh = 8
            ratio = (val - vmin) / (vmax - vmin) if vmax > vmin else 0
            cv2.rectangle(vis, (x, y), (x+bw, y+bh), (60,60,60), -1)
            cv2.rectangle(vis, (x, y), (x+int(bw*np.clip(ratio,0,1)), y+bh), col, -1)
            cv2.putText(vis, f"{label}: {val:.2f}", (x, y-4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220,220,220), 1)

        _bar(10,  panel_y+18, rel_thresh,         140, 230, "L(auto)",    (100,200,255))
        _bar(10,  panel_y+48, self.sobel_thresh,   5,   45, "Sobel 1/2", (255,180,50))
        _bar(160, panel_y+18, self.sigma_mult,     0.5, 2.5, "Sigma 5/6", (150,255,100))
        _bar(160, panel_y+48, self.gate_sigma,     0.1, 1.5, "Gate 3/4", (200,100,255))
        _bar(310, panel_y+18, float(self.adapt_block),31,101, "Block 7/8", (180,180,50))
        _bar(310, panel_y+48, float(-self.adapt_C),   2,  15, "AC 9/0", (50,200,200))
        _bar(460, panel_y+18, self.clr_conf_thresh, 0.05, 0.8, "CLR Conf ( )", (100,150,250))

        cv2.putText(vis, "ROI: QWER/ASDF/UIOP/JKL; | 1-0=Thresh | ( / )=CLR | SPACE=freeze | ENTER=save",
                    (10, panel_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180,180,180), 1)
        return vis

    def _handle_key(self, k):
        s = STEP
        if   k==ord('q'): self.roi[0][1]=max(0,self.roi[0][1]-s)
        elif k==ord('w'): self.roi[0][1]=min(self.H,self.roi[0][1]+s)
        elif k==ord('e'): self.roi[0][0]=max(0,self.roi[0][0]-s)
        elif k==ord('r'): self.roi[0][0]=min(self.W,self.roi[0][0]+s)
        elif k==ord('a'): self.roi[1][1]=max(0,self.roi[1][1]-s)
        elif k==ord('s'): self.roi[1][1]=min(self.H,self.roi[1][1]+s)
        elif k==ord('d'): self.roi[1][0]=max(0,self.roi[1][0]-s)
        elif k==ord('f'): self.roi[1][0]=min(self.W,self.roi[1][0]+s)
        elif k==ord('u'): self.roi[3][1]=max(0,self.roi[3][1]-s)
        elif k==ord('i'): self.roi[3][1]=min(self.H,self.roi[3][1]+s)
        elif k==ord('o'): self.roi[3][0]=max(0,self.roi[3][0]-s)
        elif k==ord('p'): self.roi[3][0]=min(self.W,self.roi[3][0]+s)
        elif k==ord('j'): self.roi[2][1]=max(0,self.roi[2][1]-s)
        elif k==ord('k'): self.roi[2][1]=min(self.H,self.roi[2][1]+s)
        elif k==ord('l'): self.roi[2][0]=max(0,self.roi[2][0]-s)
        elif k==ord(';'): self.roi[2][0]=min(self.W,self.roi[2][0]+s)
        elif k==ord('1'): self.sobel_thresh = max(5, self.sobel_thresh - 1)
        elif k==ord('2'): self.sobel_thresh = min(50, self.sobel_thresh + 1)
        elif k==ord('3'): self.gate_sigma = max(0.1, round(self.gate_sigma - 0.05, 2))
        elif k==ord('4'): self.gate_sigma = min(1.5, round(self.gate_sigma + 0.05, 2))
        elif k==ord('5'): self.sigma_mult = max(0.5, round(self.sigma_mult - 0.05, 2))
        elif k==ord('6'): self.sigma_mult = min(2.5, round(self.sigma_mult + 0.05, 2))
        elif k==ord('7'): self.adapt_block = max(11, self.adapt_block - 10); self.adapt_block|=1
        elif k==ord('8'): self.adapt_block = min(101, self.adapt_block + 10); self.adapt_block|=1
        elif k==ord('9'): self.adapt_C = min(-2, self.adapt_C + 1)
        elif k==ord('0'): self.adapt_C = max(-15, self.adapt_C - 1)
        elif k==ord('('): self.clr_conf_thresh = max(0.05, round(self.clr_conf_thresh - 0.01, 2))
        elif k==ord(')'): self.clr_conf_thresh = min(0.95, round(self.clr_conf_thresh + 0.01, 2))
        elif k==32: self._frozen = not self._frozen; self._frozen_frame = self._get_frame() if self._frozen else None
        elif k==ord('z'): self.roi = self._load_settings()
        elif k==13: self.save()
        elif k==27: self._running = False

    def save(self):
        roi_lines = "\n".join(f"    ({p[0]}, {p[1]})," for p in self.roi)
        content = (f"IMG_W = {self.W}\nIMG_H = {self.H}\nROI_POINTS = [\n{roi_lines}\n]\n"
                   f"SOBEL_THRESH = {self.sobel_thresh}\nSIGMA_MULT = {self.sigma_mult}\n"
                   f"ADAPT_BLOCK = {self.adapt_block}\nADAPT_C = {self.adapt_C}\n"
                   f"GATE_SIGMA = {self.gate_sigma}\nCLR_CONF_THRESH = {self.clr_conf_thresh}\n")
        with open(self.config_path, 'w') as f: f.write(content)
        if self.detector:
            if hasattr(self.detector, '_build_transforms'): self.detector._build_transforms('hood')
            if hasattr(self.detector, 'conf_threshold'): self.detector.conf_threshold = self.clr_conf_thresh
        print("[TUNER] Saved.")

    def render(self, frame=None):
        if not self._running: return None
        frame = frame if frame is not None else self._get_frame()
        if frame is None: return None
        mask, rel = self._apply_mask(frame)
        return self._draw_overlay(frame, mask, rel)

    def feed_key(self, k): self._handle_key(k)
    def close(self): self._running = False

import threading
import tkinter as tk
from tkinter import ttk

TC = {
    "bg":     "#0d0f18", "bg2":    "#13161f", "bg3":    "#1c2030",
    "bg4":    "#252a3a", "accent": "#ffc83c", "green":  "#3cdc7a",
    "blue":   "#388bfd", "orange": "#ff9d1a", "red":    "#f04040",
    "text":   "#dde4f0", "muted":  "#6a7490", "border": "#2a3048",
    "tip_bg": "#080a12", "tip_fg": "#c4ccde",
}
FACTORY_DEFAULTS = {
    "EAR Sens":      22,
    "EAR Time (ds)": 15,
    "MAR Sens":      50,
    "MAR Time (ds)": 15,
    "Yaw Min":       -30,
    "Yaw Max":        30,
    "Pitch Min":     -20,
    "Pitch Max":      20,
    "Roll Min":      -25,
    "Roll Max":       25,
    "Yaw Time (ds)": 20,
    "Max BPM":       30,
    "Hand (ds)":     30,
    "Sleep Min (ds)":  5,
    "Sleep Max (ds)": 15,
    "HR High":        110,
    "HR Time (ds)":   20,
    "BR Low":          8,
    "BR High":        25,
    "BR Time (ds)":   20,
    "Detect Conf":   50,
    "Track Conf":    50,
    "Speed km/h":     0,
}
MODULE_TOOLTIPS = {
    "Face Mesh":       "Renders 468-point MediaPipe mesh\nover eyes and mouth regions.",
    "Dashboard":       "Real-time telemetry graphs:\nEAR, MAR, PERCLOS, head pose.",
    "Emotion AI":      "HSEmotion-ONNX (EfficientNet-B0)\ncognitive state from face crop.",
    "Hands Tracker":   "Detects if a hand enters the\ndriver's facial bounding box.",
    "Strict Gesture":  "Invalidate thumbs-up if\nthe hand obstructs the face.",
    "Fatigue Score":   "Composite 0-100 fatigue index\nfrom PERCLOS, blink rate, yawns.",
    "Session Logging": "Writes timestamped alert events\nto a JSON log for post-trip review.",
    "Microsleep":      "Detects ultra-brief eye closures\n(0.1–0.4 s) as microsleep events.",
    "Night Mode":      "Monitors frame brightness and\nwarns when lighting is too low.",
    "Heart Rate":      "rPPG (POS algorithm) heart rate\nfrom forehead RGB. Needs ~6 s warm-up.",
    "Breath Rate":     "Respiratory rate from forehead\ngreen-channel oscillation (~15 s warm-up).",
}
PARAM_TOOLTIPS = {
    "EAR Sens": "Eye Aspect Ratio threshold (×100).\nWhen EAR drops below this value the eye\nis considered closed. Lower = less sensitive.\nDefault 22 → threshold 0.22\nRecommended: 18–26.",
    "EAR Time (ds)": "ds = deciseconds (1 ds = 0.1 s).\nEAR must stay BELOW threshold for this long\nbefore the drowsiness alarm fires.\n15 ds = 1.5 s.  Recommended: 10–20 ds.",
    "MAR Sens": "Mouth Aspect Ratio threshold (×100).\nHigher values require a wider-open mouth\nbefore a yawn is detected.\nDefault 50 → threshold 0.50  Recommended: 40–60.",
    "MAR Time (ds)": "ds = deciseconds (1 ds = 0.1 s).\nMouth must stay ABOVE threshold for this long\nbefore the yawn alarm fires.\n15 ds = 1.5 s.  Recommended: 10–20 ds.",
    "Yaw Min": "Minimum head yaw (degrees). Turn left.\nDefault -30°.",
    "Yaw Max": "Maximum head yaw (degrees). Turn right.\nDefault 30°.",
    "Pitch Min": "Minimum head pitch (degrees). Look down.\nDefault -20°.",
    "Pitch Max": "Maximum head pitch (degrees). Look up.\nDefault 20°.",
    "Roll Min": "Minimum head roll (degrees). Tilt left.\nDefault -25°.",
    "Roll Max": "Maximum head roll (degrees). Tilt right.\nDefault 25°.",
    "Yaw Time (ds)": "ds = deciseconds (1 ds = 0.1 s).\nHow long the head must EXCEED any pose limit\nbefore the distraction alarm fires.\n20 ds = 2.0 s.  Recommended: 15–25 ds.",
    "Max BPM": "Maximum allowed blink rate (blinks/minute).\nExceeding this over a 60-second window\ntriggers a fatigue alarm.  Recommended: 25–40.",
    "Hand (ds)": "How long (deciseconds) a hand can cover\nthe face bounding box before an obstruction\nalarm fires.  30 ds = 3.0 seconds.",
    "Sleep Min (ds)": "Minimum eye-closure duration (deciseconds)\nto register as a microsleep event.\n5 ds = 0.5 s.  Recommended: 3–8.",
    "Sleep Max (ds)": "Maximum eye-closure duration (deciseconds)\nstill counted as microsleep (vs full drowsy).\n15 ds = 1.5 s.  Recommended: 10–20.",
    "HR High": "Heart-rate upper alert threshold (BPM).\nSustained HR above this for HR Time triggers\na warning.  Recommended: 100–130.",
    "HR Time (ds)": "How long (deciseconds) HR must stay above\nthreshold before an alert fires.\n20 ds = 2.0 seconds.",
    "BR Low": "Breath-rate lower alert threshold (BrPM).\nBelow this value triggers a slow-breathing\nwarning.  Recommended: 6–10.",
    "BR High": "Breath-rate upper alert threshold (BrPM).\nAbove this value triggers a fast-breathing\nwarning.  Recommended: 22–30.",
    "BR Time (ds)": "How long (deciseconds) breath rate must stay\noutside normal range before an alert fires.\n20 ds = 2.0 seconds.",
    "Detect Conf": "MediaPipe face detection confidence (×100).\nLower = detects faces in harder lighting/angles\nbut may produce false positives.\nDefault 50 → 0.50.  Recommended: 30–70.\nClick 'Apply' to activate without restart.",
    "Track Conf": "MediaPipe face tracking confidence (×100).\nLower = holds track longer on partial faces.\nDefault 50 → 0.50.  Recommended: 30–70.\nClick 'Apply' to activate without restart.",
}

import json
import os

def save_config(cfg):
    try:
        _dms_path = os.environ.get('DMS_WORKSPACE', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'dms_workspace_face_mesh')))
        cfg_path = os.path.join(_dms_path, 'dms_config.json')
        with open(cfg_path, 'w') as f:
            json.dump(cfg, f, indent=4)
        print(f"[DMS Tuner] Saved config to {cfg_path}")
    except Exception as e:
        print(f"[DMS Tuner] Failed to save config: {e}")

class Tooltip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.widget.bind("<Enter>", self.enter)
        self.widget.bind("<Leave>", self.leave)
        self.id = None
        self.tw = None

    def enter(self, event=None):
        self.schedule()

    def leave(self, event=None):
        self.unschedule()
        self.hidetip()

    def schedule(self):
        self.unschedule()
        self.id = self.widget.after(500, self.showtip)

    def unschedule(self):
        id_ = self.id
        self.id = None
        if id_:
            self.widget.after_cancel(id_)

    def showtip(self, event=None):
        x = y = 0
        x, y, cx, cy = self.widget.bbox("insert")
        x += self.widget.winfo_rootx() + 25
        y += self.widget.winfo_rooty() + 20
        self.tw = tk.Toplevel(self.widget)
        self.tw.wm_overrideredirect(True)
        self.tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(self.tw, text=self.text, justify='left',
                         background=TC["tip_bg"], foreground=TC["tip_fg"],
                         relief='solid', borderwidth=1,
                         font=("tahoma", "8", "normal"))
        label.pack(ipadx=1)

    def hidetip(self):
        tw = self.tw
        self.tw = None
        if tw:
            tw.destroy()

class TunerGUI:
    def __init__(self, cfg_full: dict, toggles: dict):
        self._cfg_full  = cfg_full
        self.toggles    = toggles
        self._vars      = {}
        self._tog_vars  = {}
        self._stat_labels = {}

        cur_prof  = cfg_full.get("current_profile", "Default")
        self._cfg = cfg_full.get("profiles", {}).get(cur_prof, FACTORY_DEFAULTS.copy())

        self.state = {
            "save_req": False, "delete_req": False,
            "reset_req": False, "cam_switch": False,
            "identify_req": False,
            "enroll_req":      False,
            "reinit_face_req": False,
            "calibrate_req":   False,
            "export_req":      False,
            "params": dict(self._cfg),
        }
        self._live = {
            "ear": 0.0, "mar": 0.0, "bpm": 0, "perclos": 0.0,
            "yaw": 0, "pitch": 0, "roll": 0, "fps": 0, "gaze": "—",
            "emotion": "—", "style": "—", "fatigue": 0,
            "driver": cur_prof, "microsleeps": 0, "session_alerts": 0,
            "hr_bpm": 0, "hr_conf": 0.0, "br_bpm": 0, "br_conf": 0.0,
            "attention": 100, "speed": 0, "posture": "OK",
            "seatbelt": "—", "passengers": 0, "escalation": 0,
        }
        self._live_lock = threading.Lock()
        self._running   = True

        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="dms-tuner")
        self._thread.start()

    def push_live(self, **kwargs):
        with self._live_lock:
            self._live.update(kwargs)

    def get_params(self) -> dict:
        return dict(self.state["params"])

    def set_status(self, msg: str):
        try:
            self.root.after(0, lambda: self._status_var.set(msg))
        except Exception:
            pass

    def load_profile(self, name: str):
        if "profiles" not in self._cfg_full: self._cfg_full["profiles"] = {}
        if name in self._cfg_full["profiles"]:
            self._cfg_full["current_profile"] = name
            self._cfg = self._cfg_full["profiles"][name]
            self.state["params"] = dict(self._cfg)
            self.root.after(0, self._sync_ui_to_params)
            self.push_live(driver=name)
            self.set_status(f"Profile '{name}' loaded.")

    def _sync_ui_to_params(self):
        for k, v in self.state["params"].items():
            if k in self._vars:
                self._vars[k].set(v)
        if hasattr(self, "_prof_name_var"):
            self._prof_name_var.set(self._cfg_full.get("current_profile", "Default"))

    def stop(self):
        self._running = False
        try: self.root.quit()
        except Exception: pass

    # ── Tkinter main ──────────────────────────────────────────────────────────
    def _run(self):
        self.root = tk.Tk()
        self.root.title("DMS Control Panel  —  v4.0")
        self.root.configure(bg=TC["bg"])
        self.root.resizable(True, True)
        self.root.minsize(560, 500)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Horizontal.TScale",
                        background=TC["bg2"], troughcolor=TC["bg4"],
                        sliderlength=16, sliderthickness=14)
        style.configure("Vertical.TScrollbar",
                        background=TC["bg4"], troughcolor=TC["bg2"],
                        arrowcolor=TC["muted"])

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_stats()
        self.root.mainloop()

    def _build_ui(self):
        # ── Fixed header (never scrolls) ──────────────────────────────────────
        hdr = tk.Frame(self.root, bg=TC["bg3"],
                       highlightbackground=TC["border"], highlightthickness=1) 
        hdr.pack(fill="x", side="top")
        tk.Label(hdr, text="DMS Control Panel",
                 bg=TC["bg3"], fg=TC["text"],
                 font=("Segoe UI", 13, "bold"), padx=14, pady=9).pack(side="left")
        tk.Label(hdr, text="v4.0",
                 bg=TC["bg3"], fg=TC["muted"],
                 font=("Segoe UI", 9), padx=10).pack(side="right")

        # ── Fixed bottom bars (pack before the scroll area so they anchor) ───
        status_bar = tk.Label(self.root, textvariable=tk.StringVar(value="System ready."),
                              bg=TC["bg3"], fg=TC["muted"],
                              font=("Segoe UI", 9), padx=12, pady=4, anchor="w")
        self._status_var = status_bar.cget("textvariable")
        # Re-bind textvariable properly
        self._status_var = tk.StringVar(value="System ready.")
        status_bar.config(textvariable=self._status_var)
        status_bar.pack(fill="x", side="bottom")

        btn_outer = tk.Frame(self.root, bg=TC["bg3"],
                             highlightbackground=TC["border"], highlightthickness=1)
        btn_outer.pack(fill="x", side="bottom")
        bf = tk.Frame(btn_outer, bg=TC["bg3"])
        bf.pack(padx=10, pady=7)
        self._mk_btn(bf, "Global Save",   self._save_global,  TC["orange"])    
        self._mk_btn(bf, "Factory Reset", self._reset,        TC["bg4"])       
        self._mk_btn(bf, "Switch Camera", self._switch_cam,   TC["blue"])      
        self._mk_btn(bf, "Calibrate",     self._req_calibrate,TC["green"])     
        self._mk_btn(bf, "Export Report", self._req_export,   TC["orange"])    

        # ── Scrollable body ───────────────────────────────────────────────────
        scroll_outer = tk.Frame(self.root, bg=TC["bg"])
        scroll_outer.pack(fill="both", expand=True, side="top")

        _vbar = ttk.Scrollbar(scroll_outer, orient="vertical")
        _vbar.pack(side="right", fill="y")

        self._scroll_canvas = tk.Canvas(scroll_outer, bg=TC["bg"],
                                        highlightthickness=0,
                                        yscrollcommand=_vbar.set)
        self._scroll_canvas.pack(side="left", fill="both", expand=True)        
        _vbar.config(command=self._scroll_canvas.yview)

        # Inner frame that holds all panels
        scroll_frame = tk.Frame(self._scroll_canvas, bg=TC["bg"])
        self._scroll_win_id = self._scroll_canvas.create_window(
            (0, 0), window=scroll_frame, anchor="nw")

        def _on_frame_resize(e):
            self._scroll_canvas.configure(
                scrollregion=self._scroll_canvas.bbox("all"))
        scroll_frame.bind("<Configure>", _on_frame_resize)

        def _on_canvas_resize(e):
            self._scroll_canvas.itemconfig(
                self._scroll_win_id, width=e.width)
        self._scroll_canvas.bind("<Configure>", _on_canvas_resize)

        def _on_mousewheel(e):
            self._scroll_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
        def _on_mousewheel_linux(e):
            self._scroll_canvas.yview_scroll(-1 if e.num == 4 else 1, "units") 
        self._scroll_canvas.bind_all("<MouseWheel>",   _on_mousewheel)
        self._scroll_canvas.bind_all("<Button-4>",     _on_mousewheel_linux)   
        self._scroll_canvas.bind_all("<Button-5>",     _on_mousewheel_linux)   

        # ── Content inside scroll_frame ───────────────────────────────────────
        prof = tk.Frame(scroll_frame, bg=TC["bg2"],
                        highlightbackground=TC["border"], highlightthickness=1)
        prof.pack(fill="x", padx=10, pady=5)
        tk.Label(prof, text="Driver Profiles",
                 bg=TC["bg3"], fg=TC["muted"],
                 font=("Segoe UI", 9, "bold"),
                 padx=10, pady=4, anchor="w").pack(fill="x")
        pi = tk.Frame(prof, bg=TC["bg2"], padx=10, pady=8)
        pi.pack(fill="x")
        tk.Label(pi, text="Active:", bg=TC["bg2"], fg=TC["text"]).pack(side="left")

        self._prof_name_var = tk.StringVar(value=self._cfg_full.get("current_profile", "Default"))
        self._prof_combo = ttk.Combobox(pi, textvariable=self._prof_name_var,  
                                        values=list(self._cfg_full.get("profiles", {}).keys()),
                                        font=("Segoe UI", 10, "bold"), width=11)
        self._prof_combo.pack(side="left", padx=5)

        def _on_prof_select(e):
            sel = self._prof_name_var.get()
            if sel in self._cfg_full.get("profiles", {}):
                self.load_profile(sel)

        self._prof_combo.bind("<<ComboboxSelected>>", _on_prof_select)
        self._mk_btn(pi, "Save",   self._save_profile,  TC["blue"])
        self._mk_btn(pi, "Del",    self._delete_profile, TC["red"])
        self._mk_btn(pi, "Enroll", self._enroll_face,   TC["green"])
        self._mk_btn(pi, "Re-ID",  self._req_identify,  TC["accent"])

        body  = tk.Frame(scroll_frame, bg=TC["bg"])
        body.pack(fill="both", expand=True, padx=10, pady=8)
        left  = tk.Frame(body, bg=TC["bg"])
        right = tk.Frame(body, bg=TC["bg"])
        left.pack( side="left",  fill="both", expand=True, padx=(0, 5))        
        right.pack(side="right", fill="both", expand=True, padx=(5, 0))        

        self._toggle_section(left)
        self._slider_section(left, "Drowsiness Detection", [
            ("EAR threshold  (×100)",  "EAR Sens",      10, 60, "{:.0f}"),     
            ("Alarm hold-time  (ds)",  "EAR Time (ds)", 5,  50, "{:.0f}"),     
        ])
        self._slider_section(left, "Yawn Detection", [
            ("MAR threshold  (×100)",  "MAR Sens",      20, 90, "{:.0f}"),     
            ("Alarm hold-time  (ds)",  "MAR Time (ds)", 5,  50, "{:.0f}"),     
        ])
        self._slider_section(left, "Heart Rate Alert", [
            ("High threshold  (BPM)", "HR High",      60, 180, "{:.0f}"),      
            ("Alert hold-time  (ds)", "HR Time (ds)", 5,  60,  "{:.0f}"),      
        ])
        self._slider_section(left, "Breath Rate Alert", [
            ("Low threshold  (BrPM)", "BR Low",       4,  20, "{:.0f}"),       
            ("High threshold  (BrPM)","BR High",      15, 40, "{:.0f}"),       
            ("Alert hold-time  (ds)", "BR Time (ds)", 5,  60, "{:.0f}"),       
        ])
        self._slider_section(left, "Speed Adaptive", [
            ("Vehicle speed  (km/h)", "Speed km/h",   0, 200, "{:.0f}"),       
        ])

        self._slider_section(right, "Distraction Detection (Head Pose Limits)", [
            ("Yaw Minimum  (°)", "Yaw Min",  -60, -10, "{:+.0f}"),
            ("Yaw Maximum  (°)", "Yaw Max",   10,  60, "{:+.0f}"),
            ("Pitch Minimum (°)", "Pitch Min",-45, -10, "{:+.0f}"),
            ("Pitch Maximum (°)", "Pitch Max", 10,  45, "{:+.0f}"),
            ("Roll Minimum  (°)", "Roll Min", -45, -10, "{:+.0f}"),
            ("Roll Maximum  (°)", "Roll Max",  10,  45, "{:+.0f}"),
            ("Alarm hold-time (ds)", "Yaw Time (ds)", 5, 50, "{:.0f}"),
        ])
        self._slider_section(right, "Blink & Fatigue", [
            ("Max blink rate  (BPM)", "Max BPM",   10, 60, "{:.0f}"),
            ("Hand-cover time  (ds)", "Hand (ds)", 5,  60, "{:.0f}"),
        ])
        self._slider_section(right, "Microsleep Timing", [
            ("Min closure  (ds)",  "Sleep Min (ds)", 2, 20, "{:.0f}"),
            ("Max closure  (ds)",  "Sleep Max (ds)", 5, 40, "{:.0f}"),
        ])
        self._slider_section(right, "Face Detection", [
            ("Detection conf  (×100)", "Detect Conf", 20, 90, "{:.0f}"),       
            ("Tracking conf   (×100)", "Track Conf",  20, 90, "{:.0f}"),       
        ])
        face_apply_row = tk.Frame(right, bg=TC["bg"])
        face_apply_row.pack(fill="x", pady=2, padx=4)
        self._mk_btn(face_apply_row, "Apply Detection Settings",
                     self._apply_face_detection, TC["blue"])

        self._stats_section(right)

    def _toggle_section(self, parent):
        card = tk.Frame(parent, bg=TC["bg3"],
                        highlightbackground=TC["border"], highlightthickness=1)
        card.pack(fill="x", pady=4)
        tk.Label(card, text="Active Modules", bg=TC["bg3"], fg=TC["muted"],    
                 font=("Segoe UI", 9, "bold"), padx=10, pady=4, anchor="w").pack(fill="x")
        inner = tk.Frame(card, bg=TC["bg3"])
        inner.pack(fill="x", padx=8, pady=4)

        for key, on in self.toggles.items():
            row = tk.Frame(inner, bg=TC["bg3"])
            row.pack(fill="x", pady=2)
            bv = tk.BooleanVar(value=on)
            self._tog_vars[key] = bv

            def _cb(k=key, v=bv):
                self.toggles[k] = v.get()

            tk.Checkbutton(row, text=key, variable=bv, command=_cb,
                           bg=TC["bg3"], fg=TC["text"], selectcolor=TC["bg4"], 
                           activebackground=TC["bg3"], activeforeground=TC["text"],
                           font=("Segoe UI", 10), cursor="hand2").pack(side="left")

            if key in MODULE_TOOLTIPS:
                tip_btn = tk.Label(row, text="?", bg=TC["bg3"], fg=TC["muted"],
                                   font=("Segoe UI", 9, "bold"),
                                   width=2, cursor="question_arrow",
                                   relief="flat", padx=2)
                tip_btn.pack(side="left", padx=4)
                Tooltip(tip_btn, MODULE_TOOLTIPS[key])

    def _slider_section(self, parent, title, rows):
        card = tk.Frame(parent, bg=TC["bg2"],
                        highlightbackground=TC["border"], highlightthickness=1)
        card.pack(fill="x", pady=4)
        tk.Label(card, text=title, bg=TC["bg3"], fg=TC["muted"],
                 font=("Segoe UI", 9, "bold"), padx=10, pady=4, anchor="w").pack(fill="x")
        inner = tk.Frame(card, bg=TC["bg2"])
        inner.pack(fill="x", padx=8, pady=6)
        for label, key, lo, hi, fmt in rows:
            self._slider_row(inner, label, key, lo, hi, fmt)

    def _slider_row(self, parent, label, key, lo, hi, fmt):
        row = tk.Frame(parent, bg=TC["bg2"])
        row.pack(fill="x", pady=3)
        tk.Label(row, text=label, bg=TC["bg2"], fg=TC["text"],
                 font=("Segoe UI", 9), width=22, anchor="w").pack(side="left") 

        var = tk.DoubleVar(value=self._cfg.get(key, FACTORY_DEFAULTS.get(key, 0)))    
        self._vars[key] = var

        ent = tk.Entry(row, bg=TC["bg4"], fg=TC["accent"], insertbackground="white",
                       borderwidth=0, font=("Segoe UI", 9, "bold"),
                       width=4, justify="center")
        ent.insert(0, fmt.format(var.get()))
        ent.pack(side="right", padx=2)

        if key in PARAM_TOOLTIPS:
            tip_btn = tk.Label(row, text="?", bg=TC["bg3"], fg=TC["muted"],    
                               font=("Segoe UI", 9, "bold"), width=2,
                               cursor="question_arrow", relief="flat", padx=2) 
            tip_btn.pack(side="right", padx=1)
            Tooltip(tip_btn, PARAM_TOOLTIPS[key])

        def _reset_val(v=var, k=key, e=ent, f=fmt):
            val = FACTORY_DEFAULTS.get(k, lo)
            v.set(val)
            e.delete(0, tk.END); e.insert(0, f.format(val))
            self.state["params"][k] = val

        rst = tk.Label(row, text="↺", bg=TC["bg2"], fg=TC["muted"],
                       font=("Segoe UI", 10), cursor="hand2", padx=2)
        rst.pack(side="right", padx=1)
        rst.bind("<Button-1>", lambda e: _reset_val())

        def _on_change(val, e=ent, f=fmt, k=key):
            v = float(val)
            e.delete(0, tk.END); e.insert(0, f.format(v))
            self.state["params"][k] = int(round(v))

        sl = ttk.Scale(row, from_=lo, to=hi, variable=var, orient="horizontal",
                       command=_on_change)
        sl.pack(side="left", fill="x", expand=True, padx=4)

        def _on_entry(ev, v_obj=var, k_obj=key, l_obj=lo, h_obj=hi):
            try:
                val = float(ev.widget.get())
                val = max(l_obj, min(h_obj, val))
                v_obj.set(val)
                self.state["params"][k_obj] = int(round(val))
            except ValueError:
                ev.widget.delete(0, tk.END)
                ev.widget.insert(0, fmt.format(v_obj.get()))

        ent.bind("<Return>",   _on_entry)
        ent.bind("<FocusOut>", _on_entry)

    def _stats_section(self, parent):
        card = tk.Frame(parent, bg=TC["bg2"],
                        highlightbackground=TC["border"], highlightthickness=1)
        card.pack(fill="x", pady=4)
        tk.Label(card, text="Live Metrics", bg=TC["bg3"], fg=TC["muted"],      
                 font=("Segoe UI", 9, "bold"), padx=10, pady=4, anchor="w").pack(fill="x")
        inner = tk.Frame(card, bg=TC["bg2"])
        inner.pack(fill="x", padx=8, pady=5)

        for key, label in [
            ("driver",         "Active Driver"),
            ("ear",            "EAR"),
            ("mar",            "MAR"),
            ("bpm",            "Blink rate (BPM)"),
            ("perclos",        "PERCLOS (%)"),
            ("yaw",            "Yaw (°)"),
            ("pitch",          "Pitch (°)"),
            ("roll",           "Roll (°)"),
            ("gaze",           "Gaze zone"),
            ("emotion",        "Emotion"),
            ("style",          "Drive style"),
            ("fatigue",        "Fatigue score"),
            ("attention",      "Attention score"),
            ("microsleeps",    "Microsleeps"),
            ("session_alerts", "Session alerts"),
            ("hr_bpm",         "Heart Rate (BPM)"),
            ("br_bpm",         "Breath Rate (BrPM)"),
            ("speed",          "Speed (km/h)"),
            ("posture",        "Posture"),
            ("seatbelt",       "Seatbelt"),
            ("passengers",     "Passengers"),
            ("escalation",     "Escalation level"),
            ("fps",            "FPS"),
        ]:
            row = tk.Frame(inner, bg=TC["bg2"])
            row.pack(fill="x", pady=1)
            tk.Label(row, text=label + ":", bg=TC["bg2"], fg=TC["muted"],      
                     font=("Segoe UI", 9), width=18, anchor="w").pack(side="left")
            lbl = tk.Label(row, text="—", bg=TC["bg2"], fg=TC["accent"],       
                           font=("Segoe UI", 9, "bold"), anchor="w")
            lbl.pack(side="left")
            self._stat_labels[key] = lbl

    def _poll_stats(self):
        with self._live_lock:
            d = dict(self._live)

        updates = {
            "driver":         (str(d.get("driver", "—")),       TC["accent"]), 
            "ear":            (f"{d['ear']:.3f}",                TC["accent"]),
            "mar":            (f"{d['mar']:.3f}",                TC["accent"]),
            "bpm":            (str(d["bpm"]),                    TC["accent"]),
            "perclos":        (f"{d['perclos']:.1f}",            TC["accent"]),
            "yaw":            (f"{int(d['yaw']):+d}°",            TC["accent"]),
            "pitch":          (f"{int(d.get('pitch', 0)):+d}°",   TC["accent"]),
            "roll":           (f"{int(d.get('roll', 0)):+d}°",    TC["accent"]),
            "gaze":           (str(d["gaze"]),
                               TC["green"] if d["gaze"] == "FORWARD" else TC["orange"]),
            "emotion":        (str(d["emotion"]),                TC["accent"]),
            "style":          (str(d["style"]),
                               {"FOCUSED":    TC["green"],
                                "RELAXED":    TC["green"],
                                "AGGRESSIVE": TC["red"],
                                "DISTRACTED": TC["orange"]}.get(str(d["style"]), TC["accent"])),
            "fatigue":        (f"{d['fatigue']}%",               TC["accent"]),
            "microsleeps":    (str(d["microsleeps"]),
                               TC["green"] if d["microsleeps"] == 0 else TC["orange"]),
            "session_alerts": (str(d["session_alerts"]),
                               TC["green"] if d["session_alerts"] == 0 else TC["red"]),
            "hr_bpm":         (f"{d.get('hr_bpm', 0)} BPM" if d.get('hr_bpm', 0) > 0 else "warming…",
                               TC["green"] if 55 <= d.get('hr_bpm', 0) <= 100 else
                               TC["orange"] if d.get('hr_bpm', 0) > 0 else TC["muted"]),
            "br_bpm":         (f"{d.get('br_bpm', 0)} BrPM" if d.get('br_bpm', 0) > 0 else "warming…",
                               TC["green"] if 10 <= d.get('br_bpm', 0) <= 20 else
                               TC["orange"] if d.get('br_bpm', 0) > 0 else TC["muted"]),
            "attention":      (f"{d.get('attention', 100)}%",
                               TC["green"]  if d.get('attention', 100) >= 70   
                               else TC["orange"] if d.get('attention', 100) >= 40 else TC["red"]),
            "speed":          (f"{d.get('speed', 0)} km/h", TC["accent"]),     
            "posture":        (str(d.get("posture", "OK")),
                               TC["green"] if d.get("posture") == "OK" else TC["orange"]),
            "seatbelt":       (str(d.get("seatbelt", "—")),
                               TC["green"] if d.get("seatbelt") == "ON" else TC["orange"]),
            "passengers":     (str(d.get("passengers", 0)), TC["accent"]),     
            "escalation":     (str(d.get("escalation", 0)),
                               TC["green"]  if d.get("escalation", 0) == 0     
                               else TC["orange"] if d.get("escalation", 0) <= 2 else TC["red"]),
            "fps":            (str(d["fps"]),
                               TC["green"]  if d["fps"] >= 20
                               else TC["orange"] if d["fps"] >= 10 else TC["red"]),
        }
        for key, (txt, col) in updates.items():
            lbl = self._stat_labels.get(key)
            if lbl:
                lbl.config(text=txt, fg=col)

        if self._running:
            self.root.after(250, self._poll_stats)

    def _save_profile(self):
        name = self._prof_name_var.get().strip() or "Default"
        if "profiles" not in self._cfg_full: self._cfg_full["profiles"] = {}
        self._cfg_full["profiles"][name] = dict(self.state["params"])
        self._cfg_full["current_profile"] = name
        save_config(self._cfg_full)
        if hasattr(self, "_prof_combo"):
            self._prof_combo["values"] = list(self._cfg_full["profiles"].keys())
        self.state["save_req"] = True
        self._status_var.set(f"Profile '{name}' saved.")
        self.push_live(driver=name)

    def _delete_profile(self):
        name = self._prof_name_var.get().strip()
        if "profiles" in self._cfg_full and name in self._cfg_full["profiles"] and name != "Default":
            del self._cfg_full["profiles"][name]
            self._cfg_full["current_profile"] = "Default"
            save_config(self._cfg_full)
            if hasattr(self, "_prof_combo"):
                self._prof_combo["values"] = list(self._cfg_full["profiles"].keys())
            self.load_profile("Default")
            self.state["delete_req"] = name
            self._status_var.set(f"Profile '{name}' deleted.")

    def _save_global(self):
        save_config(self._cfg_full)
        self._status_var.set("All profiles saved.")

    def _req_identify(self):
        self.state["identify_req"] = True
        self._status_var.set("Face recognition active…")

    def _enroll_face(self):
        import tkinter.simpledialog as sd
        cur_name = self._prof_name_var.get().strip() or "Default"
        name = sd.askstring("Enroll Face",
                            "Driver name to enroll\n(type a new name to create a new profile):",
                            initialvalue=cur_name, parent=self.root)
        if name and name.strip():
            name = name.strip()
            self.state["enroll_req"] = name
            
            # Immediately create/save profile for the new name
            if "profiles" not in self._cfg_full:
                self._cfg_full["profiles"] = {}
            self._cfg_full["profiles"][name] = dict(self.state["params"])
            self._cfg_full["current_profile"] = name
            save_config(self._cfg_full)
            
            if hasattr(self, "_prof_combo"):
                self._prof_combo["values"] = list(self._cfg_full["profiles"].keys())
            
            # Load it into UI and update live status
            self._prof_name_var.set(name)
            self.push_live(driver=name)
            self._status_var.set(f"Enrolled and saved profile '{name}'.")       

    def _apply_face_detection(self):
        self.state["reinit_face_req"] = True
        self._status_var.set("Applying face detection settings…")

    def _reset(self):
        for k, v in FACTORY_DEFAULTS.items():
            if k in self._vars:
                self._vars[k].set(v)
                self.state["params"][k] = v
        self._status_var.set("Factory defaults restored.")

    def _req_calibrate(self):
        self.state["calibrate_req"] = True
        self._status_var.set("Calibration wizard starting…")

    def _req_export(self):
        self.state["export_req"] = True
        self._status_var.set("Exporting trip report…")

    def _switch_cam(self):
        self.state["cam_switch"] = True
        self._status_var.set("Camera switch requested…")

    def _on_close(self):
        self._running = False
        self.root.destroy()

    def _mk_btn(self, parent, text, cmd, colour):
        fg = TC["bg"] if colour == TC["accent"] else TC["text"]
        tk.Button(parent, text=text, command=cmd, bg=colour, fg=fg,
                  font=("Segoe UI", 9, "bold"), relief="flat", cursor="hand2", 
                  padx=12, pady=6,
                  activebackground=colour, activeforeground=fg).pack(side="left", padx=4)

import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import csv
import os

class AnnotationTool:
    def __init__(self, root):
        self.root = root
        self.root.title("DMS Behavioral Annotation Tool")
        
        # --- Variables ---
        self.video_path = ""
        self.cap = None
        self.fps = 30.0
        self.total_frames = 0
        
        self.epoch_duration = 5.0 # seconds
        self.epoch_overlap = 1.0  # seconds
        self.epoch_step = self.epoch_duration - self.epoch_overlap
        
        self.current_epoch_idx = 0
        self.is_playing = False
        self.current_frame = 0
        
        self.judge_id = tk.StringVar(value="Annotator_1")
        self.nav_buttons = [] # Store references to the grid buttons
        
        # Checkbox states
        self.check_vars = {
            "Normal Blinking": tk.BooleanVar(),
            "Increased Blink Rate": tk.BooleanVar(),
            "Prolonged Closure": tk.BooleanVar(),
            "Focused Forward": tk.BooleanVar(),
            "Checking Mirrors": tk.BooleanVar(),
            "Checking Dashboard": tk.BooleanVar(),
            "Brief Off-Road": tk.BooleanVar(),
            "Sustained Off-Road": tk.BooleanVar(),
            "Head Droop/Nodding": tk.BooleanVar(),
            "Neutral": tk.BooleanVar(),
            "Brow Furrowing": tk.BooleanVar(),
            "Lip Tightening": tk.BooleanVar(),
            "Visible Frustration/Stress": tk.BooleanVar(),
            "Yawning": tk.BooleanVar(),
            "Talking/Vocalizing": tk.BooleanVar(),
            "Hand on Face/Head": tk.BooleanVar(),
            "Holding Phone/Device": tk.BooleanVar(),
            "Interacting with Infotainment": tk.BooleanVar(),
            "Slouching/Poor Posture": tk.BooleanVar()
        }
        
        # Mutex Groups to prevent contradictory selections
        self.mutex_groups = [
            ("Normal Blinking", "Increased Blink Rate", "Prolonged Closure"),
            ("Focused Forward", "Checking Mirrors", "Checking Dashboard", "Brief Off-Road", "Sustained Off-Road"),
            ("Neutral", "Brow Furrowing", "Lip Tightening", "Visible Frustration/Stress", "Yawning", "Talking/Vocalizing")
        ]
        self._trace_active = True
        
        self.annotations = {} # epoch_idx -> dict of states
        
        self.build_ui()
        self.update_epoch_info()

    def _add_checkbox_with_help(self, parent, text, var_key, help_text):
        frame = tk.Frame(parent)
        frame.pack(fill=tk.X, anchor=tk.W)
        cb = tk.Checkbutton(frame, text=text, variable=self.check_vars[var_key])
        cb.pack(side=tk.LEFT)
        
        lbl = tk.Label(frame, text="[?]", fg="blue", cursor="hand2")
        lbl.pack(side=tk.LEFT, padx=5)
        lbl.bind("<Button-1>", lambda e, title=text, msg=help_text: messagebox.showinfo(title, msg))

    def build_ui(self):
        # --- Main Layout ---
        self.video_frame = tk.Frame(self.root)
        self.video_frame.pack(side=tk.LEFT, padx=10, pady=10)
        
        self.control_frame = tk.Frame(self.root)
        self.control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)
        
        # --- Epoch Navigation Grid ---
        self.nav_frame = tk.LabelFrame(self.video_frame, text="Epoch Navigation (Red = Missing, Green = Complete)", padx=5, pady=5)
        self.nav_frame.pack(fill=tk.X, pady=(0, 10))
        
        # --- Video Display ---
        self.canvas = tk.Canvas(self.video_frame, width=800, height=450, bg="black")
        self.canvas.pack()
        
        self.time_label = tk.Label(self.video_frame, text="00:00 / 00:00", font=("Helvetica", 14))
        self.time_label.pack(pady=5)
        
        # --- Controls ---
        btn_frame = tk.Frame(self.video_frame)
        btn_frame.pack(pady=5)
        
        tk.Button(btn_frame, text="Load Video", command=self.load_video, width=15).grid(row=0, column=0, padx=5)
        self.btn_play = tk.Button(btn_frame, text="Play/Pause Epoch", command=self.toggle_play, width=15)
        self.btn_play.grid(row=0, column=1, padx=5)
        tk.Button(btn_frame, text="< Prev Epoch", command=self.prev_epoch, width=15).grid(row=0, column=2, padx=5)
        tk.Button(btn_frame, text="Next Epoch >", command=self.next_epoch, width=15).grid(row=0, column=3, padx=5)
        
        # --- Annotation Panel ---
        # Judge ID
        judge_frame = tk.Frame(self.control_frame)
        judge_frame.pack(fill=tk.X, pady=(0, 10))
        tk.Label(judge_frame, text="Judge ID:", font=("Helvetica", 12, "bold")).pack(side=tk.LEFT)
        tk.Entry(judge_frame, textvariable=self.judge_id, font=("Helvetica", 12)).pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)

        tk.Label(self.control_frame, text="Epoch Annotation", font=("Helvetica", 16, "bold")).pack(pady=10)
        self.epoch_label = tk.Label(self.control_frame, text="Epoch: 0 (0.0s - 5.0s)", font=("Helvetica", 12))
        self.epoch_label.pack(pady=5)
        
        # Ocular
        lf_ocular = tk.LabelFrame(self.control_frame, text="Ocular Metrics", padx=5, pady=5)
        lf_ocular.pack(fill=tk.X, pady=5)
        self._add_checkbox_with_help(lf_ocular, "Eyes Open / Normal Blinking", "Normal Blinking", "Normal rate of blinking, no signs of drowsiness.")
        self._add_checkbox_with_help(lf_ocular, "Increased Blink Rate", "Increased Blink Rate", "Significantly faster blinking than normal, often a precursor to drowsiness.")
        self._add_checkbox_with_help(lf_ocular, "Prolonged Closure / Micro-sleeps", "Prolonged Closure", "Eyes closed for longer than a normal blink (e.g., > 500ms), indicating micro-sleeps.")
        
        # Gaze & Head
        lf_gaze = tk.LabelFrame(self.control_frame, text="Gaze & Head Pose", padx=5, pady=5)
        lf_gaze.pack(fill=tk.X, pady=5)
        self._add_checkbox_with_help(lf_gaze, "Focused Forward (Center)", "Focused Forward", "Gaze is directed at the road ahead.")
        self._add_checkbox_with_help(lf_gaze, "Checking Mirrors", "Checking Mirrors", "Glancing at the rearview or side mirrors.")
        self._add_checkbox_with_help(lf_gaze, "Checking Dashboard", "Checking Dashboard", "Glancing down at the speedometer or instrument cluster.")
        self._add_checkbox_with_help(lf_gaze, "Glancing Off-Road (Brief < 2s)", "Brief Off-Road", "Looking away from the road for less than 2 seconds.")
        self._add_checkbox_with_help(lf_gaze, "Sustained Off-Road Gaze (>= 2s)", "Sustained Off-Road", "Looking away from the road for 2 seconds or longer. High risk.")
        self._add_checkbox_with_help(lf_gaze, "Head Droop / Nodding", "Head Droop/Nodding", "Head falling forward or bobbing due to sleepiness.")
        
        # Facial Expressions
        lf_face = tk.LabelFrame(self.control_frame, text="Facial Expressions", padx=5, pady=5)
        lf_face.pack(fill=tk.X, pady=5)
        self._add_checkbox_with_help(lf_face, "Neutral Expression", "Neutral", "Normal, relaxed facial expression.")
        self._add_checkbox_with_help(lf_face, "Brow Furrowing / Frowning", "Brow Furrowing", "Wrinkling of the forehead, indicating confusion, concentration, or stress.")
        self._add_checkbox_with_help(lf_face, "Lip Tightening / Biting", "Lip Tightening", "Pressing lips together, often a sign of stress or frustration.")
        self._add_checkbox_with_help(lf_face, "Visible Frustration / Stress", "Visible Frustration/Stress", "Clear signs of anger, agitation, or high stress.")
        self._add_checkbox_with_help(lf_face, "Yawning", "Yawning", "Opening mouth wide and inhaling deeply, a clear sign of fatigue.")
        self._add_checkbox_with_help(lf_face, "Talking / Vocalizing", "Talking/Vocalizing", "Driver is speaking, singing, or vocalizing.")
        
        # Hands & Posture
        lf_hands = tk.LabelFrame(self.control_frame, text="Hands & Posture", padx=5, pady=5)
        lf_hands.pack(fill=tk.X, pady=5)
        self._add_checkbox_with_help(lf_hands, "Hand on Face / Head", "Hand on Face/Head", "Driver is resting their hand on their face, chin, or head.")
        self._add_checkbox_with_help(lf_hands, "Holding Phone / Device", "Holding Phone/Device", "Driver is visibly holding a mobile phone or other handheld device.")
        self._add_checkbox_with_help(lf_hands, "Interacting w/ Infotainment", "Interacting with Infotainment", "Operating the car's touch screen, radio, or climate controls.")
        self._add_checkbox_with_help(lf_hands, "Slouching / Poor Posture", "Slouching/Poor Posture", "Slumping down in the seat, losing upright posture.")
        
        # Save Button
        tk.Button(self.control_frame, text="Save & Export CSV", command=self.export_csv, bg="green", fg="white", font=("Helvetica", 12, "bold")).pack(pady=20, fill=tk.X)

        # Attach variable traces for mutual exclusivity
        for name, var in self.check_vars.items():
            # Pass the name into the lambda scope properly using default argument n=name
            var.trace_add("write", lambda *args, n=name: self._on_check_change(n))

    def _on_check_change(self, changed_name):
        if not self._trace_active: return
        if not self.check_vars[changed_name].get(): return # Only enforce if the box is being CHECKED
        
        for group in self.mutex_groups:
            if changed_name in group:
                self._trace_active = False # Suspend trace to prevent recursive loops
                for other_name in group:
                    if other_name != changed_name:
                        self.check_vars[other_name].set(False)
                self._trace_active = True
                break
        # Force a UI update to reflect the newly saved annotation color on the progress bar
        self.save_current_annotations(update_ui=False)
        self.show_frame()

    def _build_nav_grid(self):
        for widget in self.nav_frame.winfo_children():
            widget.destroy()
        self.nav_buttons.clear()
        
        # Determine grid dimensions (max 20 cols)
        max_cols = 20
        
        for i in range(self.total_epochs):
            r = i // max_cols
            c = i % max_cols
            btn = tk.Button(self.nav_frame, text=str(i), width=3, bg="salmon", 
                            command=lambda idx=i: self.jump_to_epoch(idx))
            btn.grid(row=r, column=c, padx=1, pady=1)
            self.nav_buttons.append(btn)
            
    def _update_nav_colors(self):
        for i, btn in enumerate(self.nav_buttons):
            is_completed = False
            if i in self.annotations and any(self.annotations[i].values()):
                is_completed = True
                
            btn.config(bg="lightgreen" if is_completed else "salmon")
            
            if i == self.current_epoch_idx:
                btn.config(relief=tk.SUNKEN, borderwidth=3, font=("Helvetica", 9, "bold"))
            else:
                btn.config(relief=tk.RAISED, borderwidth=1, font=("Helvetica", 9, "normal"))

    def jump_to_epoch(self, epoch_idx):
        if not self.cap: return
        self.save_current_annotations()
        self.current_epoch_idx = epoch_idx
        self.load_current_annotations()
        self.seek_to_epoch_start()
        self.show_frame()

    def load_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mkv")])
        if not path: return
        
        if self.cap: self.cap.release()
        
        self.video_path = path
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        video_duration = self.total_frames / self.fps
        self.total_epochs = max(1, int(video_duration / self.epoch_step))
        
        self.current_epoch_idx = 0
        self.annotations = {}
        self.clear_checkboxes()
        self._build_nav_grid()
        self.seek_to_epoch_start()
        self.show_frame()

    def get_epoch_times(self):
        start_t = self.current_epoch_idx * self.epoch_step
        end_t = start_t + self.epoch_duration
        return start_t, end_t

    def update_epoch_info(self):
        start_t, end_t = self.get_epoch_times()
        self.epoch_label.config(text=f"Epoch: {self.current_epoch_idx} ({start_t:.1f}s - {end_t:.1f}s)")
        if self.cap:
            cur_t = self.current_frame / self.fps
            tot_t = self.total_frames / self.fps
            self.time_label.config(text=f"{cur_t:.1f}s / {tot_t:.1f}s")

    def seek_to_epoch_start(self):
        if not self.cap: return
        start_t, _ = self.get_epoch_times()
        self.current_frame = int(start_t * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        self.is_playing = False
        self.update_epoch_info()
        
    def show_frame(self):
        if not self.cap: return
        
        # Temporarily save current frame pos so we can read it and restore it
        current_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        ret, frame = self.cap.read()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos) # Reset so we don't advance when paused
        
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (800, 450))
            img = ImageTk.PhotoImage(image=Image.fromarray(frame))
            self.canvas.create_image(0, 0, anchor=tk.NW, image=img)
            self.canvas.image = img
            self.update_epoch_info()
            self._update_nav_colors()

    def toggle_play(self):
        if not self.cap: return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_loop()

    def play_loop(self):
        if not self.is_playing or not self.cap: return
        
        start_t, end_t = self.get_epoch_times()
        cur_t = self.current_frame / self.fps
        
        if cur_t >= end_t:
            self.is_playing = False
            self.seek_to_epoch_start()
            self.show_frame()
            return
            
        ret, frame = self.cap.read()
        if ret:
            self.current_frame += 1
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (800, 450))
            img = ImageTk.PhotoImage(image=Image.fromarray(frame))
            self.canvas.create_image(0, 0, anchor=tk.NW, image=img)
            self.canvas.image = img
            self.update_epoch_info()
            
            # Loop delay
            safe_fps = max(self.fps, 1.0)
            delay = int(1000 / safe_fps)
            self.root.after(delay, self.play_loop)
        else:
            self.is_playing = False

    def save_current_annotations(self, update_ui=True):
        state = {k: v.get() for k, v in self.check_vars.items()}
        self.annotations[self.current_epoch_idx] = state
        if update_ui:
            self.show_frame()

    def load_current_annotations(self):
        self.clear_checkboxes()
        if self.current_epoch_idx in self.annotations:
            for k, v in self.annotations[self.current_epoch_idx].items():
                self.check_vars[k].set(v)

    def clear_checkboxes(self):
        for var in self.check_vars.values():
            var.set(False)

    def next_epoch(self):
        if not self.cap: return
        self.save_current_annotations()
        self.current_epoch_idx += 1
        self.load_current_annotations()
        self.seek_to_epoch_start()
        self.show_frame()

    def prev_epoch(self):
        if not self.cap or self.current_epoch_idx == 0: return
        self.save_current_annotations()
        self.current_epoch_idx -= 1
        self.load_current_annotations()
        self.seek_to_epoch_start()
        self.show_frame()

    def export_csv(self):
        self.save_current_annotations() # Save current before export
        
        if not self.annotations:
            messagebox.showwarning("Warning", "No annotations to save!")
            return
            
        judge_name = self.judge_id.get().strip() or "Unknown_Judge"
        default_filename = f"{judge_name}_annotation.csv"
            
        out_path = filedialog.asksaveasfilename(defaultextension=".csv", 
                                                initialfile=default_filename,
                                                filetypes=[("CSV files", "*.csv")])
        if not out_path: return
        
        headers = ["judge_id", "epoch_idx", "start_time", "end_time"] + list(self.check_vars.keys())
        
        with open(out_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            
            for epoch_idx in sorted(self.annotations.keys()):
                start_t = epoch_idx * self.epoch_step
                end_t = start_t + self.epoch_duration
                
                row = {
                    "judge_id": judge_name,
                    "epoch_idx": epoch_idx,
                    "start_time": f"{start_t:.1f}",
                    "end_time": f"{end_t:.1f}"
                }
                
                # Convert bools to 1/0
                for k, v in self.annotations[epoch_idx].items():
                    row[k] = 1 if v else 0
                    
                writer.writerow(row)
                
        messagebox.showinfo("Success", f"Annotations successfully exported to\n{os.path.basename(out_path)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = AnnotationTool(root)
    root.mainloop()

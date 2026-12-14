import time
import os
import csv

class DiagnosticLogger:
    def __init__(self, filename='data/diagnostic_log.csv'):
        self.filename = filename
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # Open file in append mode if it exists, otherwise write mode
        exists = os.path.exists(filename)
        self.file = open(filename, 'a', newline='', buffering=1)
        self.writer = csv.writer(self.file)
        
        if not exists:
            header = [
                "timestamp", "frame_idx", 
                "speed_kmh", "cte_m", "heading_err", "curvature",
                "steer_cmd", "drive_mode", "lane_ok",
                "detect_time_ms", "control_time_ms", "total_time_ms",
                "status_msg", "failure_reason"
            ]
            self.writer.writerow(header)
            
        self.frame_idx = 0
        self._start_time = time.time()

    def log(self, speed_kmh, cte_m, heading_err, curvature, 
            steer_cmd, drive_mode, lane_ok, 
            detect_time_ms, control_time_ms, 
            status_msg="", failure_reason=""):
        
        self.frame_idx += 1
        total_time_ms = detect_time_ms + control_time_ms
        
        row = [
            f"{time.time():.3f}",
            self.frame_idx,
            f"{speed_kmh:.2f}",
            f"{cte_m:.4f}",
            f"{heading_err:.4f}",
            f"{curvature:.2f}",
            f"{steer_cmd:.4f}",
            drive_mode,
            lane_ok,
            f"{detect_time_ms:.2f}",
            f"{control_time_ms:.2f}",
            f"{total_time_ms:.2f}",
            status_msg,
            failure_reason
        ]
        self.writer.writerow(row)

    def close(self):
        if hasattr(self, 'file'):
            self.file.close()

    def __del__(self):
        self.close()

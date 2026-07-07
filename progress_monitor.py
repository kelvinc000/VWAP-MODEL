"""Real-time download progress monitor.

Run in a separate terminal while downloader_flatfile.py is running.

Usage:
    python3 progress_monitor.py
"""

import tkinter as tk
from tkinter import font
import json
import time
from pathlib import Path
from datetime import timedelta

DATA_DIR    = Path("/Users/kelvinchow/Desktop/trading_data_flatfile")
STATUS_FILE = DATA_DIR / "download_status.json"
LOG_FILE    = DATA_DIR / "download.log"

# --- COLORS & THEME ---

BG   = "#0d1117"
CARD = "#161b22"
CARD2= "#1c2128"
ACC  = "#4da6ff"
GRN  = "#3fb950"
RED  = "#f85149"
YEL  = "#e3b341"
FG   = "#e6edf3"
DIM  = "#7d8590"
BRDR = "#30363d"

# --- DASHBOARD ---

class Dashboard:
    def __init__(self, root):
        self.root         = root
        self.speed_history = []
        self.last_status  = {}

        root.title("Download Monitor")
        root.configure(bg=BG)
        root.geometry("920x680")
        root.resizable(True, True)

        fmono  = font.Font(family="Menlo", size=11)
        fbig   = font.Font(family="Menlo", size=22, weight="bold")
        fmed   = font.Font(family="Menlo", size=13, weight="bold")
        fsmall = font.Font(family="Menlo", size=10)
        flabel = font.Font(family="Menlo", size=9)

        self.fsmall = fsmall
        self.flabel = flabel
        self.fmed   = fmed

        # Title bar
        title_row = tk.Frame(root, bg=BG)
        title_row.pack(fill="x", padx=16, pady=(14,6))
        tk.Label(title_row, text="◉  DOWNLOAD MONITOR",
                 font=fmed, bg=BG, fg=ACC).pack(side="left")
        self.lbl_ts = tk.Label(title_row, text="waiting...",
                                font=fsmall, bg=BG, fg=DIM)
        self.lbl_ts.pack(side="right")

        # Step label
        self.lbl_step = tk.Label(root, text="Initializing...",
                                  font=fsmall, bg=BG, fg=DIM)
        self.lbl_step.pack(anchor="w", padx=16)

        # Stat cards
        cards_row = tk.Frame(root, bg=BG)
        cards_row.pack(fill="x", padx=16, pady=(8,0))

        self.stat_labels = {}
        stats = [
            ("done",    "DONE",      "0",         GRN),
            ("total",   "TOTAL",     "—",         FG),
            ("pct",     "PROGRESS",  "0.0%",      ACC),
            ("speed",   "SPEED",     "0/s",       YEL),
            ("eta",     "ETA",       "--:--:--",  DIM),
            ("errors",  "ERRORS",    "0",         DIM),
        ]
        for key, label, init, color in stats:
            f = tk.Frame(cards_row, bg=CARD, padx=12, pady=10)
            f.pack(side="left", expand=True, fill="both", padx=3)
            tk.Label(f, text=label, font=flabel, bg=CARD, fg=DIM).pack(anchor="w")
            v = tk.Label(f, text=init, font=fmed,  bg=CARD, fg=color)
            v.pack(anchor="w")
            self.stat_labels[key] = (v, color)

        # Progress bar
        pb_outer = tk.Frame(root, bg=BG, padx=16)
        pb_outer.pack(fill="x", pady=(10,0))
        self.canvas_pb = tk.Canvas(pb_outer, height=28, bg=CARD,
                                    highlightthickness=1,
                                    highlightbackground=BRDR)
        self.canvas_pb.pack(fill="x")

        # Sparkline
        spark_hdr = tk.Frame(root, bg=BG)
        spark_hdr.pack(fill="x", padx=16, pady=(10,2))
        tk.Label(spark_hdr, text="CALLS / SEC  (60s window)",
                 font=flabel, bg=BG, fg=DIM).pack(side="left")
        self.lbl_peak = tk.Label(spark_hdr, text="",
                                  font=flabel, bg=BG, fg=DIM)
        self.lbl_peak.pack(side="right")

        self.canvas_spark = tk.Canvas(root, height=90, bg=CARD,
                                       highlightthickness=1,
                                       highlightbackground=BRDR)
        self.canvas_spark.pack(fill="x", padx=16)

        # Log
        tk.Label(root, text="LOG", font=flabel, bg=BG, fg=DIM
                 ).pack(anchor="w", padx=16, pady=(10,2))

        log_outer = tk.Frame(root, bg=CARD, highlightthickness=1,
                              highlightbackground=BRDR)
        log_outer.pack(fill="both", expand=True, padx=16, pady=(0,14))

        sb = tk.Scrollbar(log_outer, bg=CARD, troughcolor=CARD2,
                           activebackground=ACC)
        sb.pack(side="right", fill="y")

        self.log_box = tk.Text(
            log_outer, font=fsmall, bg=CARD, fg=FG,
            relief="flat", bd=0, wrap="none",
            yscrollcommand=sb.set, state="disabled",
            selectbackground=ACC, insertbackground=FG,
        )
        self.log_box.pack(fill="both", expand=True, padx=6, pady=4)
        sb.config(command=self.log_box.yview)

        self.log_box.tag_configure("err",  foreground=RED)
        self.log_box.tag_configure("warn", foreground=YEL)
        self.log_box.tag_configure("info", foreground=FG)
        self.log_box.tag_configure("dim",  foreground=DIM)

        self._tick()

    # Read status
    def read_status(self):
        try:
            raw = STATUS_FILE.read_text()
            return json.loads(raw)
        except:
            return {}

    def read_log(self):
        try:
            lines = LOG_FILE.read_text(errors="replace").splitlines()
            return lines[-40:]
        except:
            return []

    # Update tick
    def _tick(self):
        try:
            s = self.read_status()
            if s:
                self.last_status = s
                self._refresh(s)
        except Exception as e:
            pass
        self.root.after(1000, self._tick)

    def _refresh(self, s):
        import time as _t
        from datetime import datetime

        done   = s.get("done",   0)
        total  = s.get("total",  0)
        errors = s.get("errors", 0)
        speed  = s.get("speed",  0.0)
        pct    = s.get("pct",    0.0)
        step   = s.get("step",   "")
        eta_s  = s.get("eta_secs", 0)
        ts     = s.get("ts", 0)

        # Timestamp staleness check
        age = _t.time() - ts if ts else 999
        if age > 10:
            self.lbl_ts.config(text=f"last update {int(age)}s ago", fg=RED)
        else:
            self.lbl_ts.config(
                text=datetime.now().strftime("%H:%M:%S"), fg=DIM)

        self.lbl_step.config(text=f"  {step}")

        # Speed history
        self.speed_history.append(speed)
        if len(self.speed_history) > 60:
            self.speed_history.pop(0)

        # ETA
        if eta_s > 0:
            eta_str = str(timedelta(seconds=int(eta_s)))
        else:
            eta_str = "--:--:--"

        # Stat cards
        vals = {
            "done"  : (f"{done:,}",     GRN  if done > 0 else DIM),
            "total" : (f"{total:,}",    FG),
            "pct"   : (f"{pct:.1f}%",   ACC),
            "speed" : (f"{speed:.1f}/s",YEL  if speed > 0 else DIM),
            "eta"   : (eta_str,         DIM),
            "errors": (f"{errors}",     RED  if errors > 0 else DIM),
        }
        for key, (val, color) in vals.items():
            lbl, _ = self.stat_labels[key]
            lbl.config(text=val, fg=color)

        # Progress bar
        self.canvas_pb.delete("all")
        w = self.canvas_pb.winfo_width()
        if w > 10:
            filled = int(w * pct / 100)
            self.canvas_pb.create_rectangle(
                0, 0, w, 28, fill=CARD2, outline="")
            if filled > 0:
                # Gradient-ish effect with two rectangles
                self.canvas_pb.create_rectangle(
                    0, 0, filled, 28, fill="#1a3a5c", outline="")
                self.canvas_pb.create_rectangle(
                    0, 0, filled, 14, fill=ACC, outline="")
            self.canvas_pb.create_text(
                w // 2, 14,
                text=f"{pct:.1f}%   {done:,} / {total:,}   {eta_str} remaining",
                font=self.fsmall, fill=FG)

        # Sparkline
        self.canvas_spark.delete("all")
        sw = self.canvas_spark.winfo_width()
        sh = 90
        hist = self.speed_history
        if sw > 10 and len(hist) > 1:
            mx = max(hist) if max(hist) > 0 else 1
            self.lbl_peak.config(text=f"peak {mx:.1f}/s", fg=DIM)

            pts = []
            for i, v in enumerate(hist):
                x = int(i / (len(hist) - 1) * (sw - 2)) + 1
                y = int(sh - 8 - (v / mx) * (sh - 20))
                pts.append((x, y))

            # Fill
            poly = [(1, sh)] + pts + [(sw - 1, sh)]
            flat = [c for p in poly for c in p]
            self.canvas_spark.create_polygon(flat, fill="#0d2a40", outline="")

            # Line
            for i in range(len(pts) - 1):
                self.canvas_spark.create_line(
                    pts[i][0],   pts[i][1],
                    pts[i+1][0], pts[i+1][1],
                    fill=ACC, width=2, smooth=True)

            # Current value dot
            if pts:
                cx, cy = pts[-1]
                self.canvas_spark.create_oval(
                    cx-4, cy-4, cx+4, cy+4, fill=ACC, outline=BG, width=2)
                self.canvas_spark.create_text(
                    cx + 8, cy, anchor="w",
                    text=f"{speed:.1f}/s", font=self.fsmall, fill=YEL)

        # Log
        lines = self.read_log()
        self.log_box.config(state="normal")
        self.log_box.delete("1.0", "end")
        for line in lines:
            if "[ERROR]" in line or "ERROR" in line:
                tag = "err"
            elif "[WARNING]" in line or "Retry" in line or "pool is full" in line:
                tag = "warn"
            elif "[INFO]" in line:
                tag = "info"
            else:
                tag = "dim"
            self.log_box.insert("end", line + "\n", tag)
        self.log_box.see("end")
        self.log_box.config(state="disabled")


def main():
    root = tk.Tk()
    app  = Dashboard(root)
    root.update_idletasks()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    w  = 920; h = 680
    root.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")
    root.mainloop()

if __name__ == "__main__":
    main()

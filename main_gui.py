import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import threading
import json
import os
import register_face
import object_detector

VEHICLE_HISTORY_PATH = "vehicle_history.json"
WATCHLIST_PATH       = "watchlist.json"

class SecurityDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Security & Tracking Dashboard")
        self.geometry("750x650")
        self.configure(padx=20, pady=20)

        style = ttk.Style(self)
        style.theme_use('clam')

        # ── Notebook (tabs) ──────────────────────────────────────────────────
        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True)

        controls_tab = ttk.Frame(notebook, padding=15)
        notebook.add(controls_tab, text="🔐  Security Controls")

        vehicles_tab = ttk.Frame(notebook, padding=15)
        notebook.add(vehicles_tab, text="🚗  Vehicle Log")

        self._build_controls_tab(controls_tab)
        self._build_vehicles_tab(vehicles_tab)

        notebook.bind("<<NotebookTabChanged>>", self._on_tab_change)

        # In-memory watchlist (synced with watchlist.json)
        self._watchlist = object_detector.load_watchlist()
        self._refresh_watchlist_display()

    # ─────────────────────────────────────────────────────────────────────────
    # Tab 1 — Security Controls
    # ─────────────────────────────────────────────────────────────────────────
    def _build_controls_tab(self, parent):
        # ── Face Registration ─────────────────────────────────────────────────
        reg_frame = ttk.LabelFrame(parent, text="Face Registration", padding=15)
        reg_frame.pack(fill=tk.X, pady=10)

        ttk.Label(reg_frame, text="Person Name:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        self.name_entry = ttk.Entry(reg_frame, width=30)
        self.name_entry.grid(row=0, column=1, sticky=tk.W, padx=5, pady=5)

        bf1 = ttk.Frame(reg_frame)
        bf1.grid(row=1, column=0, columnspan=2, pady=5)
        ttk.Button(bf1, text="Capture from Webcam",
                   command=self.register_via_webcam).pack(side=tk.LEFT, padx=5)
        ttk.Button(bf1, text="Upload Photo",
                   command=self.register_via_photo).pack(side=tk.LEFT, padx=5)

        # ── Detection Settings ────────────────────────────────────────────────
        det_frame = ttk.LabelFrame(parent, text="Intrusion & Detection Settings", padding=15)
        det_frame.pack(fill=tk.X, pady=10)

        # Detection mode radio buttons
        ttk.Label(det_frame, text="Detection Mode:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        self.detection_mode = tk.StringVar(value="both")
        mode_frame = ttk.Frame(det_frame)
        mode_frame.grid(row=0, column=1, sticky=tk.W, padx=5)
        ttk.Radiobutton(mode_frame, text="People Only",    variable=self.detection_mode,
                        value="people",   command=self._on_mode_change).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(mode_frame, text="Vehicles Only",  variable=self.detection_mode,
                        value="vehicles", command=self._on_mode_change).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(mode_frame, text="Both (Default)", variable=self.detection_mode,
                        value="both",     command=self._on_mode_change).pack(side=tk.LEFT, padx=4)

        # Restricted persons (hidden when vehicles-only)
        self.restrict_row = ttk.Frame(det_frame)
        self.restrict_row.grid(row=1, column=0, columnspan=2, sticky=tk.W, padx=5, pady=2)
        ttk.Label(self.restrict_row, text="Restricted Persons:").pack(side=tk.LEFT)
        self.restrict_entry = ttk.Entry(self.restrict_row, width=28)
        self.restrict_entry.insert(0, "Unknown Person")
        self.restrict_entry.pack(side=tk.LEFT, padx=6)
        ttk.Label(self.restrict_row, text="(comma separated)", foreground="gray").pack(side=tk.LEFT)

        # ── Vehicle Watchlist ─────────────────────────────────────────────────
        wl_frame = ttk.LabelFrame(parent, text="Vehicle Watchlist (tracked plates)", padding=12)
        wl_frame.pack(fill=tk.X, pady=10)

        # Manual entry row
        entry_row = ttk.Frame(wl_frame)
        entry_row.pack(fill=tk.X, pady=4)
        ttk.Label(entry_row, text="Plate (manual):").pack(side=tk.LEFT)
        self.plate_entry = ttk.Entry(entry_row, width=18)
        self.plate_entry.pack(side=tk.LEFT, padx=6)
        ttk.Button(entry_row, text="Add",
                   command=self._add_plate_manual).pack(side=tk.LEFT, padx=4)
        ttk.Button(entry_row, text="Upload Vehicle / Plate Photo",
                   command=self._add_plate_from_photo).pack(side=tk.LEFT, padx=8)

        # Watchlist display canvas (tag pills)
        self.wl_display = ttk.Frame(wl_frame)
        self.wl_display.pack(fill=tk.X, pady=4)
        ttk.Label(wl_frame, text="Active watchlist plates shown above. Click × to remove.",
                  foreground="gray").pack(anchor=tk.W)

        # ── Start Buttons ─────────────────────────────────────────────────────
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(pady=12)
        ttk.Button(btn_frame, text="▶  Start Webcam Monitor",
                   command=self.detect_via_webcam).pack(side=tk.LEFT, padx=8)
        ttk.Button(btn_frame, text="📁  Upload Video",
                   command=self.detect_via_video).pack(side=tk.LEFT, padx=8)
        ttk.Button(btn_frame, text="📹  DVR / RTSP Stream",
                   command=self.detect_via_dvr).pack(side=tk.LEFT, padx=8)

    # ─────────────────────────────────────────────────────────────────────────
    # Tab 2 — Vehicle Log
    # ─────────────────────────────────────────────────────────────────────────
    def _build_vehicles_tab(self, parent):
        summary_frame = ttk.Frame(parent)
        summary_frame.pack(fill=tk.X, pady=(0, 8))

        self.inside_label = ttk.Label(summary_frame,
                                      text="Currently Inside: 0 vehicle(s)",
                                      font=("Segoe UI", 11, "bold"), foreground="#1a7a3f")
        self.inside_label.pack(side=tk.LEFT)
        ttk.Button(summary_frame, text="⟳  Refresh",
                   command=self.refresh_vehicle_tab).pack(side=tk.RIGHT)

        cols = ("Plate", "Type", "Entry Time", "Exit Time", "Duration (s)", "Watchlisted", "Status")
        self.veh_tree = ttk.Treeview(parent, columns=cols, show="headings", height=20)

        widths = [120, 75, 145, 145, 90, 90, 80]
        for col, w in zip(cols, widths):
            self.veh_tree.heading(col, text=col)
            self.veh_tree.column(col, width=w, anchor=tk.CENTER)

        self.veh_tree.tag_configure("watchlist", background="#f8d7da")  # red tint
        self.veh_tree.tag_configure("inside",    background="#d4edda")  # green tint
        self.veh_tree.tag_configure("outside",   background="#ffffff")
        self.veh_tree.tag_configure("unknown",   background="#fff3cd")  # yellow tint

        scroll = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.veh_tree.yview)
        self.veh_tree.configure(yscrollcommand=scroll.set)
        self.veh_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.refresh_vehicle_tab()

    # ─────────────────────────────────────────────────────────────────────────
    # Watchlist helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _on_mode_change(self):
        """Show/hide restricted-persons field based on mode."""
        if self.detection_mode.get() == "vehicles":
            self.restrict_row.grid_remove()
        else:
            self.restrict_row.grid()

    def _refresh_watchlist_display(self):
        """Rebuild the pill-tag display of watchlist plates."""
        for widget in self.wl_display.winfo_children():
            widget.destroy()

        if not self._watchlist:
            ttk.Label(self.wl_display, text="(no plates in watchlist)",
                      foreground="gray").pack(side=tk.LEFT)
            return

        for plate in self._watchlist:
            pill = ttk.Frame(self.wl_display, relief="solid", borderwidth=1)
            pill.pack(side=tk.LEFT, padx=3, pady=2)
            ttk.Label(pill, text=plate, padding=(6, 2)).pack(side=tk.LEFT)
            ttk.Button(pill, text="×", width=2,
                       command=lambda p=plate: self._remove_plate(p)).pack(side=tk.LEFT)

    def _add_plate_manual(self):
        plate = self.plate_entry.get().strip().upper().replace(" ", "")
        if not plate:
            messagebox.showwarning("Warning", "Please enter a plate number.")
            return
        if plate in self._watchlist:
            messagebox.showinfo("Duplicate", f"'{plate}' is already in the watchlist.")
            return
        self._watchlist.append(plate)
        object_detector.save_watchlist(self._watchlist)
        self.plate_entry.delete(0, tk.END)
        self._refresh_watchlist_display()
        print(f"[Watchlist] Added: {plate}")

    def _add_plate_from_photo(self):
        """Extract plate from an uploaded vehicle photo, confirm, then add to watchlist."""
        file_path = filedialog.askopenfilename(
            title="Select Vehicle / Plate Photo",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")])
        if not file_path:
            return

        messagebox.showinfo("Processing", "Reading plate from photo, please wait...")

        def _extract():
            # ALPR loads its own model — run in thread to avoid freezing GUI
            plate = object_detector.extract_plate_from_image(file_path)
            self.after(0, lambda: _confirm(plate))

        def _confirm(plate):
            if not plate:
                messagebox.showwarning("Not Found",
                    "Could not read a plate from the photo.\n"
                    "Try a clearer or closer image, or enter the plate manually.")
                return

            confirmed = simpledialog.askstring(
                "Confirm Plate",
                f"Detected plate: {plate}\n\nEdit if needed, then click OK:",
                initialvalue=plate,
                parent=self)

            if confirmed:
                confirmed = confirmed.strip().upper().replace(" ", "")
                if confirmed in self._watchlist:
                    messagebox.showinfo("Duplicate", f"'{confirmed}' is already in the watchlist.")
                    return
                self._watchlist.append(confirmed)
                object_detector.save_watchlist(self._watchlist)
                self._refresh_watchlist_display()
                messagebox.showinfo("Added", f"'{confirmed}' added to watchlist ✓")

        threading.Thread(target=_extract, daemon=True).start()

    def _remove_plate(self, plate):
        if plate in self._watchlist:
            self._watchlist.remove(plate)
            object_detector.save_watchlist(self._watchlist)
            self._refresh_watchlist_display()

    # ─────────────────────────────────────────────────────────────────────────
    # Vehicle log tab
    # ─────────────────────────────────────────────────────────────────────────
    def refresh_vehicle_tab(self):
        for row in self.veh_tree.get_children():
            self.veh_tree.delete(row)

        if not os.path.exists(VEHICLE_HISTORY_PATH):
            self.inside_label.config(text="Currently Inside: 0 vehicle(s)")
            return

        with open(VEHICLE_HISTORY_PATH, "r") as f:
            history = json.load(f)

        watchlist = object_detector.load_watchlist()
        inside_count = 0

        for plate, data in history.items():
            vtype    = data.get("type", "unknown")
            inside   = data.get("currently_inside", False)
            visits   = data.get("visits", [])
            is_wl    = object_detector.fuzzy_plate_match(plate, watchlist)

            if inside:
                inside_count += 1

            for visit in visits:
                entry   = visit.get("entry") or "-"
                exit_t  = visit.get("exit")  or "-"
                dur     = visit.get("duration_sec")
                dur_str = str(dur) if dur is not None else "-"

                status = "INSIDE" if (exit_t == "-" and inside) else "DONE"

                if is_wl:
                    tag = "watchlist"
                elif status == "INSIDE":
                    tag = "inside"
                elif plate.startswith("UNDETECTED"):
                    tag = "unknown"
                else:
                    tag = "outside"

                self.veh_tree.insert("", tk.END,
                    values=(plate, vtype.title(), entry, exit_t, dur_str,
                            "⚠ YES" if is_wl else "NO", status),
                    tags=(tag,))

        self.inside_label.config(text=f"Currently Inside: {inside_count} vehicle(s)")

    def _on_tab_change(self, event):
        nb  = event.widget
        tab = nb.tab(nb.select(), "text")
        if "Vehicle" in tab:
            self.refresh_vehicle_tab()

    # ─────────────────────────────────────────────────────────────────────────
    # Thread helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _run_in_thread(self, target, **kwargs):
        threading.Thread(target=target, kwargs=kwargs, daemon=True).start()

    def register_via_webcam(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("Warning", "Please enter a name first.")
            return
        messagebox.showinfo("Starting", "Webcam will open. Please look at the camera.")
        self._run_in_thread(target=register_face.register_face, name=name, choice='1')

    def register_via_photo(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("Warning", "Please enter a name first.")
            return
        file_path = filedialog.askopenfilename(
            title="Select Photo", filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
        if not file_path:
            return
        messagebox.showinfo("Processing", "Extracting face from image...")
        self._run_in_thread(target=register_face.register_face, name=name, choice='2', img_path=file_path)

    def detect_via_webcam(self):
        restricted = self.restrict_entry.get().strip()
        mode       = self.detection_mode.get()
        watchlist  = list(self._watchlist)
        messagebox.showinfo("Starting", f"Starting Monitor in [{mode.upper()}] mode...\nPlease wait for models to load.")
        self._run_in_thread(target=object_detector.main,
                            restricted_input=restricted, choice='1',
                            detection_mode=mode, watchlist_plates=watchlist)

    def detect_via_video(self):
        restricted = self.restrict_entry.get().strip()
        mode       = self.detection_mode.get()
        watchlist  = list(self._watchlist)
        file_path  = filedialog.askopenfilename(
            title="Select Video", filetypes=[("Video Files", "*.mp4 *.avi *.mkv")])
        if not file_path:
            return
        ctrl = object_detector.PlaybackController()
        VideoControlsWindow(self, ctrl, is_stream=False)
        messagebox.showinfo("Starting", f"Processing video in [{mode.upper()}] mode...\nPlease wait for models to load.")
        self._run_in_thread(target=object_detector.main,
                            restricted_input=restricted, choice='2', video_path=file_path,
                            detection_mode=mode, watchlist_plates=watchlist,
                            playback_ctrl=ctrl)

    def detect_via_dvr(self):
        """Open a dialog to enter an RTSP URL or browse for a local DVR recording."""
        dvr_win = tk.Toplevel(self)
        dvr_win.title("DVR / RTSP Stream")
        dvr_win.geometry("520x200")
        dvr_win.resizable(False, False)
        dvr_win.grab_set()  # modal

        ttk.Label(dvr_win,
                  text="Enter an RTSP/HTTP stream URL  OR  browse for a saved DVR recording:",
                  wraplength=480).pack(padx=20, pady=(18, 6))

        url_var = tk.StringVar()
        entry_row = ttk.Frame(dvr_win)
        entry_row.pack(fill=tk.X, padx=20, pady=4)
        url_entry = ttk.Entry(entry_row, textvariable=url_var, width=48)
        url_entry.pack(side=tk.LEFT, expand=True, fill=tk.X)
        url_entry.insert(0, "rtsp://")

        def _browse():
            path = filedialog.askopenfilename(
                parent=dvr_win,
                title="Select DVR Recording",
                filetypes=[("Video Files", "*.mp4 *.avi *.mkv *.h264 *.h265 *.ts *.mov"),
                           ("All Files", "*.*")])
            if path:
                url_var.set(path)

        ttk.Button(entry_row, text="Browse…", command=_browse).pack(side=tk.LEFT, padx=(6, 0))

        hint = ttk.Label(dvr_win,
                         text="Examples:  rtsp://admin:pass@192.168.1.100:554/ch0   |   C:\\DVR\\cam1.mp4",
                         foreground="gray")
        hint.pack(pady=(2, 10))

        def _start():
            source = url_var.get().strip().strip('"').strip("'")
            if not source or source == "rtsp://":
                messagebox.showwarning("Missing Input",
                                       "Please enter an RTSP URL or select a DVR file.",
                                       parent=dvr_win)
                return
            dvr_win.destroy()
            restricted  = self.restrict_entry.get().strip()
            mode        = self.detection_mode.get()
            watchlist   = list(self._watchlist)
            is_stream   = source.lower().startswith(("rtsp://", "http://", "rtmp://"))
            ctrl        = object_detector.PlaybackController()
            VideoControlsWindow(self, ctrl, is_stream=is_stream)
            messagebox.showinfo("Starting",
                                f"Connecting to stream in [{mode.upper()}] mode…\n"
                                f"Source: {source}\n\nPlease wait for models to load.")
            self._run_in_thread(target=object_detector.main,
                                restricted_input=restricted, choice='2', video_path=source,
                                detection_mode=mode, watchlist_plates=watchlist,
                                playback_ctrl=ctrl)

        btn_row = ttk.Frame(dvr_win)
        btn_row.pack(pady=4)
        ttk.Button(btn_row, text="▶  Connect & Start", command=_start).pack(side=tk.LEFT, padx=8)
        ttk.Button(btn_row, text="Cancel", command=dvr_win.destroy).pack(side=tk.LEFT, padx=8)


# ─────────────────────────────────────────────────────────────────────────────
# Playback Controls Window
# ─────────────────────────────────────────────────────────────────────────────
class VideoControlsWindow(tk.Toplevel):
    """Floating controls: progress bar, play/pause, seek, speed."""

    def __init__(self, parent, controller, is_stream=False):
        super().__init__(parent)
        self.controller   = controller
        self.is_stream    = is_stream
        self._user_seek   = False

        self.title("Playback Controls")
        self.geometry("480x170")
        self.resizable(False, False)
        self.attributes("-topmost", True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._poll()

    def _build_ui(self):
        # Progress slider
        self.progress_var = tk.DoubleVar(value=0)
        self.slider = ttk.Scale(self, from_=0, to=100,
                                variable=self.progress_var, orient=tk.HORIZONTAL)
        self.slider.pack(fill=tk.X, padx=20, pady=(12, 0))
        if self.is_stream:
            self.slider.state(["disabled"])
        else:
            self.slider.bind("<ButtonPress-1>",   lambda e: setattr(self, '_user_seek', True))
            self.slider.bind("<ButtonRelease-1>", self._on_slider_release)

        # Time label
        self.time_lbl = ttk.Label(self, text="--:-- / --:--", foreground="gray")
        self.time_lbl.pack()

        # Transport buttons
        btn_row = ttk.Frame(self)
        btn_row.pack(pady=6)
        ttk.Button(btn_row, text="⏮  -10s",
                   command=lambda: self._seek_s(-10),
                   state="disabled" if self.is_stream else "normal"
                   ).pack(side=tk.LEFT, padx=5)
        self.play_btn = ttk.Button(btn_row, text="⏸  Pause",
                                   command=self._toggle_play)
        self.play_btn.pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_row, text="+10s  ⏭",
                   command=lambda: self._seek_s(10),
                   state="disabled" if self.is_stream else "normal"
                   ).pack(side=tk.LEFT, padx=5)

        # Speed buttons
        spd_row = ttk.Frame(self)
        spd_row.pack(pady=2)
        ttk.Label(spd_row, text="Speed:").pack(side=tk.LEFT, padx=(0, 4))
        for spd in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
            ttk.Button(spd_row, text=f"{spd}×", width=5,
                       command=lambda s=spd: self.controller.set_speed(s)
                       ).pack(side=tk.LEFT, padx=3)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    def _toggle_play(self):
        self.controller.toggle_pause()
        self.play_btn.configure(
            text="▶  Play" if self.controller.paused else "⏸  Pause")

    def _seek_s(self, delta_sec):
        self.controller.seek_by(int(delta_sec * self.controller.fps))

    def _on_slider_release(self, _event):
        if self.controller.total_frames > 0:
            pct    = self.progress_var.get() / 100
            target = int(pct * self.controller.total_frames)
            self.controller.seek_to(target)
        self._user_seek = False

    # ── Polling (updates slider & time from detection thread state) ────────────
    def _poll(self):
        ctrl = self.controller
        if ctrl.total_frames > 0 and not self._user_seek:
            pct = (ctrl.current_frame / ctrl.total_frames) * 100
            self.progress_var.set(pct)
            fps    = ctrl.fps or 30
            cur_s  = ctrl.current_frame // fps
            tot_s  = ctrl.total_frames  // fps
            self.time_lbl.configure(
                text=f"{cur_s//60:02d}:{cur_s%60:02d} / {tot_s//60:02d}:{tot_s%60:02d}")
        if self.winfo_exists():
            self.after(300, self._poll)

    def _on_close(self):
        self.controller.play()   # unblock detection thread so it can exit cleanly
        self.destroy()


if __name__ == "__main__":
    app = SecurityDashboard()
    app.mainloop()

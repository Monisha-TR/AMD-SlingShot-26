import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO


class YoloInferenceApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("IC Die Defect Detector - YOLOv8")
        self.root.geometry("1350x820")
        self.root.minsize(1200, 760)

        self.model_path = Path(r"d:\AMD SlingShot\runs\ic_die_stable\yolov8s_stable\weights\best.pt")
        self.model = None
        self.current_image_path: Path | None = None

        self.left_photo = None
        self.right_photo = None

        self._build_ui()
        self._load_model()

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Label(top, text="Model:").pack(side="left")
        self.model_var = tk.StringVar(value=str(self.model_path))
        self.model_entry = ttk.Entry(top, textvariable=self.model_var, width=95)
        self.model_entry.pack(side="left", padx=8, fill="x", expand=True)

        ttk.Button(top, text="Browse Model", command=self._browse_model).pack(side="left", padx=4)
        ttk.Button(top, text="Load Model", command=self._load_model).pack(side="left", padx=4)

        controls = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        controls.pack(fill="x")

        ttk.Button(controls, text="Upload Image", command=self._upload_image).pack(side="left", padx=(0, 10))
        ttk.Label(controls, text="Confidence:").pack(side="left")

        self.conf_var = tk.DoubleVar(value=0.25)
        conf_scale = ttk.Scale(
            controls,
            from_=0.05,
            to=0.95,
            variable=self.conf_var,
            orient="horizontal",
            length=240,
            command=lambda _v: self.conf_label.config(text=f"{self.conf_var.get():.2f}"),
        )
        conf_scale.pack(side="left", padx=6)

        self.conf_label = ttk.Label(controls, text=f"{self.conf_var.get():.2f}")
        self.conf_label.pack(side="left", padx=(0, 12))

        ttk.Button(controls, text="Run Detection", command=self._run_detection).pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(controls, textvariable=self.status_var, foreground="#1f6feb").pack(side="right")

        middle = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        middle.pack(fill="both", expand=True)

        left_panel = ttk.LabelFrame(middle, text="Input Image", padding=8)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 5))

        right_panel = ttk.LabelFrame(middle, text="Detection Output", padding=8)
        right_panel.pack(side="left", fill="both", expand=True, padx=(5, 0))

        self.input_label = ttk.Label(left_panel, anchor="center")
        self.input_label.pack(fill="both", expand=True)

        self.output_label = ttk.Label(right_panel, anchor="center")
        self.output_label.pack(fill="both", expand=True)

        bottom = ttk.LabelFrame(self.root, text="Prediction Summary", padding=8)
        bottom.pack(fill="both", expand=False, padx=10, pady=(0, 10))

        self.summary_text = tk.Text(bottom, height=8, wrap="word")
        self.summary_text.pack(fill="both", expand=True)

    def _browse_model(self):
        model_file = filedialog.askopenfilename(
            title="Select YOLO model weights",
            filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")],
        )
        if model_file:
            self.model_var.set(model_file)

    def _load_model(self):
        path = Path(self.model_var.get())
        if not path.exists():
            messagebox.showerror("Model not found", f"Model file does not exist:\n{path}")
            self.status_var.set("Model load failed")
            return

        try:
            self.model = YOLO(str(path))
            self.model_path = path
            self.status_var.set(f"Loaded model: {path.name}")
        except Exception as exc:
            messagebox.showerror("Model load error", str(exc))
            self.status_var.set("Model load failed")

    def _upload_image(self):
        image_file = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Image files", "*.jpg;*.jpeg;*.png;*.bmp;*.webp"), ("All files", "*.*")],
        )
        if not image_file:
            return

        self.current_image_path = Path(image_file)
        self._show_image(self.current_image_path, self.input_label, side="left")
        self.output_label.configure(image="")
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, f"Loaded image:\n{self.current_image_path}\n")
        self.status_var.set("Image loaded")

    def _run_detection(self):
        if self.model is None:
            messagebox.showwarning("No model", "Please load a model first.")
            return

        if self.current_image_path is None:
            messagebox.showwarning("No image", "Please upload an image first.")
            return

        conf = float(self.conf_var.get())
        self.status_var.set("Running detection...")
        self.root.update_idletasks()

        try:
            results = self.model.predict(
                source=str(self.current_image_path),
                conf=conf,
                save=False,
                verbose=False,
            )

            res = results[0]
            plotted_bgr = res.plot()
            plotted_rgb = plotted_bgr[:, :, ::-1]
            plotted_img = Image.fromarray(np.uint8(plotted_rgb))
            self._show_pil_image(plotted_img, self.output_label, side="right")

            names = self.model.names if hasattr(self.model, "names") else {}
            lines = [f"Image: {self.current_image_path.name}", f"Confidence threshold: {conf:.2f}"]

            if res.boxes is None or len(res.boxes) == 0:
                lines.append("\nNo defects detected.")
            else:
                lines.append(f"\nDetections: {len(res.boxes)}")
                for idx, box in enumerate(res.boxes, start=1):
                    cls_id = int(box.cls[0]) if box.cls is not None else -1
                    score = float(box.conf[0]) if box.conf is not None else 0.0
                    label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)

                    xyxy = box.xyxy[0].tolist()
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    lines.append(
                        f"{idx}. {label:<20} conf={score:.3f}  bbox=({x1},{y1})-({x2},{y2})"
                    )

            self.summary_text.delete("1.0", tk.END)
            self.summary_text.insert(tk.END, "\n".join(lines))
            self.status_var.set("Detection complete")

        except Exception as exc:
            messagebox.showerror("Detection error", str(exc))
            self.status_var.set("Detection failed")

    def _show_image(self, image_path: Path, target_label: ttk.Label, side: str):
        img = Image.open(image_path).convert("RGB")
        self._show_pil_image(img, target_label, side)

    def _show_pil_image(self, img: Image.Image, target_label: ttk.Label, side: str):
        max_w, max_h = 620, 520
        img_copy = img.copy()
        img_copy.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

        photo = ImageTk.PhotoImage(img_copy)
        target_label.configure(image=photo)

        if side == "left":
            self.left_photo = photo
        else:
            self.right_photo = photo


if __name__ == "__main__":
    root = tk.Tk()
    app = YoloInferenceApp(root)
    root.mainloop()

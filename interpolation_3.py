import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np


# ============================================================
# FAST 1D INTERPOLATORS
# ============================================================

def NN(tx, f0, f1):
    return np.where(tx[..., None] < 0.5, f0, f1)

def linear(tx, f0, f1):
    return f0 + tx[..., None] * (f1 - f0)


# ============================================================
# FAST CUBIC CATMULL-ROM
# ============================================================

def cubic(p0, p1, p2, p3, t):
    t2 = t * t
    t3 = t2 * t
    return (
        p1*2
        + (p2 - p0) * t[..., None]
        + (2*p0 - 5*p1 + 4*p2 - p3) * t2[..., None]
        + (-p0 + 3*p1 - 3*p2 + p3) * t3[..., None]
    ) * 0.5


# ============================================================
# FAST 2D INTERPOLATION
# ============================================================

def interp2d(img, xs, ys, method):
    H, W = img.shape[:2]

    # floor + clip w jednej operacji
    x0 = xs.astype(np.int32)
    y0 = ys.astype(np.int32)

    np.clip(x0, 0, W - 2, out=x0)
    np.clip(y0, 0, H - 2, out=y0)

    x1 = x0 + 1
    y1 = y0 + 1

    tx = xs - x0
    ty = ys - y0

    # szybkie pobieranie pikseli
    p00 = img[y0, x0]
    p01 = img[y0, x1]
    p10 = img[y1, x0]
    p11 = img[y1, x1]

    # ------------ NN ------------
    if method == "NN":
        fx0 = NN(tx, p00, p01)
        fx1 = NN(tx, p10, p11)
        return NN(ty, fx0, fx1)

    # ------------ LINEAR ------------
    if method == "linear":
        fx0 = linear(tx, p00, p01)
        fx1 = linear(tx, p10, p11)
        return linear(ty, fx0, fx1)

    # ------------ CUBIC ------------
    if method == "cubic":
        if W < 4 or H < 4:
            return interp2d(img, xs, ys, "cubic")

        xi = x0
        yi = y0
        xf = xs - xi
        yf = ys - yi

        xm1 = np.clip(xi - 1, 0, W - 1)
        x0c = xi
        x1c = np.clip(xi + 1, 0, W - 1)
        x2c = np.clip(xi + 2, 0, W - 1)

        ym1 = np.clip(yi - 1, 0, H - 1)
        y0c = yi
        y1c = np.clip(yi + 1, 0, H - 1)
        y2c = np.clip(yi + 2, 0, H - 1)

        R0 = cubic(img[ym1, x0c], img[ym1, x1c], img[ym1, x2c], img[ym1, xm1], xf)
        R1 = cubic(img[y0c, x0c], img[y0c, x1c], img[y0c, x2c], img[y0c, xm1], xf)
        R2 = cubic(img[y1c, x0c], img[y1c, x1c], img[y1c, x2c], img[y1c, xm1], xf)
        R3 = cubic(img[y2c, x0c], img[y2c, x1c], img[y2c, x2c], img[y2c, xm1], xf)

        return cubic(R0, R1, R2, R3, yf)

    raise ValueError("Unknown method")


# ============================================================
# FAST SCALE
# ============================================================

def scale_image(img, scale, method):
    H, W = img.shape[:2]

    new_W = max(1, int(W * scale))
    new_H = max(1, int(H * scale))

    xs = np.linspace(0, W - 1, new_W, dtype=np.float32)[None, :]
    ys = np.linspace(0, H - 1, new_H, dtype=np.float32)[:, None]
    xs, ys = np.broadcast_arrays(xs, ys)

    return interp2d(img, xs, ys, method)


# ============================================================
# FAST ROTATION
# ============================================================

def rotate_image(img, angle_rad, cx, cy, method):
    H, W = img.shape[:2]

    ys = np.arange(H, dtype=np.float32)[:, None] - cy
    xs = np.arange(W, dtype=np.float32)[None, :] - cx
    xs, ys = np.broadcast_arrays(xs, ys)

    c = np.cos(angle_rad)
    s = np.sin(angle_rad)

    xr = c * xs + s * ys + cx
    yr = -s * xs + c * ys + cy

    return interp2d(img, xr, yr, method)


# ============================================================
# FAST ZOOM (NN)
# ============================================================

def zoom_image(img, zoom_factor):
    if zoom_factor == 1:
        return img

    H, W = img.shape[:2]
    new_W = max(1, int(W * zoom_factor))
    new_H = max(1, int(H * zoom_factor))

    xi = (np.linspace(0, W - 1, new_W)).astype(int)
    yi = (np.linspace(0, H - 1, new_H)).astype(int)

    return img[yi[:, None], xi]


# ============================================================
# GUI
# ============================================================

class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Image Transform — FAST NumPy Edition")

        self.canvas = tk.Canvas(self.root, bg="black")
        self.canvas.pack(fill="both", expand=True)

        panel = tk.Frame(self.root)
        panel.pack()

        # ------------------ ZOOM ------------------
        zoom_frame = tk.Frame(panel)
        zoom_frame.pack(side="left")

        self.zoom_slider = tk.Scale(
            zoom_frame, from_=10, to=400, orient="horizontal",
            label="Zoom (%)", command=self.update_from_slider
        )
        self.zoom_slider.set(100)
        self.zoom_slider.pack()

        self.zoom_entry = tk.Entry(zoom_frame, width=6)
        self.zoom_entry.insert(0, "100")
        self.zoom_entry.bind("<Return>", self.update_from_entry)
        self.zoom_entry.pack()

        # ------------------ SCALE ------------------
        scale_frame = tk.Frame(panel)
        scale_frame.pack(side="left")

        self.scale_slider = tk.Scale(
            scale_frame, from_=1, to=110, orient="horizontal",
            label="Scale a (0.1–11)", command=self.update_from_slider
        )
        self.scale_slider.set(10)
        self.scale_slider.pack()

        self.scale_entry = tk.Entry(scale_frame, width=6)
        self.scale_entry.insert(0, "1.0")
        self.scale_entry.bind("<Return>", self.update_from_entry)
        self.scale_entry.pack()

        # ------------------ ROTATION ------------------
        rot_frame = tk.Frame(panel)
        rot_frame.pack(side="left")

        self.rot_slider = tk.Scale(
            rot_frame, from_=0, to=360, orient="horizontal",
            label="Rotate (°)", command=self.update_from_slider
        )
        self.rot_slider.set(0)
        self.rot_slider.pack()

        self.rot_entry = tk.Entry(rot_frame, width=6)
        self.rot_entry.insert(0, "0")
        self.rot_entry.bind("<Return>", self.update_from_entry)
        self.rot_entry.pack()

        # ------------------ METHOD ------------------
        self.method = tk.StringVar(value="linear")
        tk.OptionMenu(panel, self.method, "NN", "linear", "cubic",
                      command=lambda _: self.update_preview()).pack(side="left")

        # ------------------ LOAD / SAVE ------------------
        tk.Button(panel, text="Load image", command=self.load_image).pack(side="left")
        tk.Button(panel, text="Save result", command=self.save_image).pack(side="left")

        # ------------------ ROTATION SERIES ------------------
        series_frame = tk.Frame(panel)
        series_frame.pack(side="left")

        tk.Label(series_frame, text="Rotate step (°)").pack()
        self.series_entry = tk.Entry(series_frame, width=6)
        self.series_entry.insert(0, "12")
        self.series_entry.pack()

        tk.Button(series_frame, text="Generate rotation series",
                  command=self.generate_series).pack()

        # ------------------ SCALE SERIES ------------------
        scale_series = tk.Frame(panel)
        scale_series.pack(side="left")

        tk.Label(scale_series, text="Scale factor").pack()
        self.scale_factor_entry = tk.Entry(scale_series, width=6)
        self.scale_factor_entry.insert(0, "1.1")
        self.scale_factor_entry.pack()

        tk.Label(scale_series, text="Steps").pack()
        self.scale_steps_entry = tk.Entry(scale_series, width=6)
        self.scale_steps_entry.insert(0, "10")
        self.scale_steps_entry.pack()

        tk.Button(scale_series, text="Generate scale series",
                  command=self.generate_scale_series).pack()

        self.img = None
        self.final_img = None

        self.root.mainloop()


    # ============================================================
    # Utility
    # ============================================================

    def safe_float(self, txt, default):
        try:
            return float(txt.replace(",", "."))
        except:
            return default

    # ============================================================
    # ENTRY → SLIDER
    # ============================================================

    def update_from_entry(self, event):
        zoom = self.safe_float(self.zoom_entry.get(), 100)
        zoom = max(10, min(400, zoom))
        self.zoom_entry.delete(0, tk.END)
        self.zoom_entry.insert(0, str(int(zoom)))
        self.zoom_slider.set(int(zoom))

        a = self.safe_float(self.scale_entry.get(), 1.0)
        a = max(0.1, min(11.0, a))
        self.scale_entry.delete(0, tk.END)
        self.scale_entry.insert(0, f"{a:.2f}")
        self.scale_slider.set(int(a * 10))

        deg = self.safe_float(self.rot_entry.get(), 0.0)
        deg = max(0, min(360, deg))
        self.rot_entry.delete(0, tk.END)
        self.rot_entry.insert(0, f"{deg:.1f}")
        self.rot_slider.set(int(deg))

        self.update_preview()

    # ============================================================
    # SLIDER → ENTRY
    # ============================================================

    def update_from_slider(self, *_):
        self.zoom_entry.delete(0, tk.END)
        self.zoom_entry.insert(0, str(self.zoom_slider.get()))

        a = self.scale_slider.get() / 10.0
        self.scale_entry.delete(0, tk.END)
        self.scale_entry.insert(0, f"{a:.2f}")

        deg = self.rot_slider.get()
        self.rot_entry.delete(0, tk.END)
        self.rot_entry.insert(0, str(deg))

        self.update_preview()

    # ============================================================
    # LOAD/SAVE
    # ============================================================

    def load_image(self):
        path = filedialog.askopenfilename()
        if not path:
            return
        self.img = np.array(Image.open(path).convert("RGB"), dtype=np.float32)
        self.update_preview()

    def save_image(self):
        if self.final_img is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")]
        )
        if path:
            Image.fromarray(self.final_img).save(path)

    # ============================================================
    # ROTATION SERIES
    # ============================================================

    def generate_series(self):
        if self.img is None:
            return

        step = self.safe_float(self.series_entry.get(), 12)
        if step <= 0:
            return

        folder = filedialog.askdirectory()
        if not folder:
            return

        method = self.method.get()

        a = self.scale_slider.get() / 10.0
        scaled = scale_image(self.img, a, method)

        cx = scaled.shape[1] / 2
        cy = scaled.shape[0] / 2

        angle = 0.0

        while angle <= 360 + 1e-6:
            rad = np.deg2rad(angle)
            out = rotate_image(scaled, rad, cx, cy, method)
            out = np.clip(out, 0, 255).astype(np.uint8)

            filename = f"{folder}/rot_{int(angle)}.png"
            Image.fromarray(out).save(filename)

            print("Saved:", filename)
            angle += step

        print("Rotation series complete.")

    # ============================================================
    # SCALE SERIES
    # ============================================================

    def generate_scale_series(self):
        if self.img is None:
            return

        scale_factor = self.safe_float(self.scale_factor_entry.get(), 1.1)
        steps = int(self.safe_float(self.scale_steps_entry.get(), 10))

        if steps < 1:
            return

        folder = filedialog.askdirectory()
        if not folder:
            return

        method = self.method.get()

        orig_img = self.img.copy()
        H0, W0 = orig_img.shape[:2]

        current = orig_img.copy()

        for i in range(steps + 1):
            out = np.clip(current, 0, 255).astype(np.uint8)
            filename = f"{folder}/scale_{i}.png"
            Image.fromarray(out).save(filename)
            print("Saved:", filename)

            current = scale_image(current, scale_factor, method)

        final_restore = scale_image(current, W0 / current.shape[1], method)
        final_restore = scale_image(final_restore, H0 / final_restore.shape[0], method)
        final_restore = np.clip(final_restore, 0, 255).astype(np.uint8)

        Image.fromarray(final_restore).save(f"{folder}/scale_final_restored.png")
        print("Saved:", f"{folder}/scale_final_restored.png")

        print("Scale series complete.")

    # ============================================================
    # PREVIEW
    # ============================================================

    def update_preview(self):
        if self.img is None:
            return

        method = self.method.get()
        a = self.scale_slider.get() / 10.0
        scaled = scale_image(self.img, a, method)

        deg = self.rot_slider.get()
        angle = np.deg2rad(deg)

        cx = scaled.shape[1] / 2
        cy = scaled.shape[0] / 2

        rotated = rotate_image(scaled, angle, cx, cy, method)
        rotated = np.clip(rotated, 0, 255).astype(np.uint8)
        self.final_img = rotated

        zoom = self.zoom_slider.get() / 100.0
        preview = zoom_image(rotated, zoom)

        self.render(preview)

    # ============================================================
    # RENDER
    # ============================================================

    def render(self, img):
        h, w = img.shape[:2]
        pil = Image.fromarray(img)
        self.tk_img = ImageTk.PhotoImage(pil)
        self.canvas.config(width=w, height=h)
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)


# ============================================================
App()

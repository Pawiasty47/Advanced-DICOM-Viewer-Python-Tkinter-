import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import numpy as np
import pydicom
import os

from PIL import Image, ImageTk

class DicomViewer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DICOM Viewer")
        self.geometry("1200x800")

        self.dataset = None
        self.frames = []
        self.original_frames = []
        self.frame_index = 0
        self.zoom = 1.0
        self.offset = np.array([0.0, 0.0])
        self.is_dragging = False
        self.drag_start = None
        self.pixel_overlay = True
        self.mouse_pos = (0, 0)

        self._build_ui()
        self._bind_events()

    def _build_ui(self):
        menubar = tk.Menu(self)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Otwórz...", command=self.open_file)
        file_menu.add_command(label="Otwórz folder...", command=self.open_folder)

        file_menu.add_separator()
        file_menu.add_command(label="Wyjście", command=self.quit)
        menubar.add_cascade(label="Plik", menu=file_menu)
        self.config(menu=menubar)

        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(self, bg="black")
        self.canvas.grid(row=0, column=0, sticky="nsew")

        right_frame = tk.Frame(self)
        right_frame.grid(row=0, column=1, sticky="nsew")
        right_frame.rowconfigure(1, weight=1)
        right_frame.columnconfigure(0, weight=1)

        lbl = tk.Label(right_frame, text="Metadane DICOM", font=("Arial", 12, "bold"))
        lbl.grid(row=0, column=0, sticky="w", padx=8, pady=8)

        self.meta_tree = ttk.Treeview(right_frame, columns=("tag", "value"), show="headings")
        self.meta_tree.heading("tag", text="Atrybut")
        self.meta_tree.heading("value", text="Wartość")
        self.meta_tree.grid(row=1, column=0, sticky="nsew")

        self.status = tk.StringVar(value="Gotowe")
        status_bar = tk.Label(self, textvariable=self.status, anchor="w")
        status_bar.grid(row=1, column=0, columnspan=2, sticky="ew")

    def _bind_events(self):
        self.bind("<Up>", lambda e: self.change_frame(-1))
        self.bind("<Down>", lambda e: self.change_frame(1))
        self.canvas.bind("<ButtonPress-1>", self.on_drag_start)
        self.canvas.bind("<B1-Motion>", self.on_drag_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_drag_end)
        self.canvas.bind("<MouseWheel>", self.on_mouse_wheel)
        self.bind("<Key-p>", lambda e: self.toggle_pixel_overlay())
        self.bind("<Key-m>", lambda e: self.zoom_key())
        self.canvas.bind("<Motion>", self.on_mouse_hover)

    def on_mouse_hover(self, event):
        if not self.frames or not self.original_frames:
            return

        orig = self.original_frames[self.frame_index]
        h, w = orig.shape[:2]

        # środek canvasa
        cx = self.canvas.winfo_width() / 2
        cy = self.canvas.winfo_height() / 2

        # zamiana współrzędnych ekranu na współrzędne obrazu
        img_x = int((event.x - cx) / self.zoom + w / 2 - self.offset[0])
        img_y = int((event.y - cy) / self.zoom + h / 2 - self.offset[1])

        # jeśli poza obrazem — nie pokazujemy wartości
        if img_x < 0 or img_y < 0 or img_x >= w or img_y >= h:
            self.status.set(f"Poza obrazem | Frame {self.frame_index + 1}/{len(self.frames)} | Zoom: {self.zoom:.2f}")
            return

        val = orig[img_y, img_x]

        # konwersja wartości na tekst (ładniejsze formatowanie)
        if orig.ndim == 2:
            # sprawdź czy wartości są całkowite (np. uint16) lub float
            if float(val).is_integer():
                txt = f"{int(val)}"
            else:
                txt = f"{val:.2f}"
        else:
            # RGB/RGBA itp.
            try:
                comps = [int(v) if float(v).is_integer() else round(float(v),2) for v in val]
                txt = ",".join(map(str, comps))
            except Exception:
                txt = str(val)

        # ustaw wartość w status barze
        self.status.set(
            f"Pixel ({img_x}, {img_y}) = {txt} | Frame {self.frame_index + 1}/{len(self.frames)} | Zoom: {self.zoom:.2f}"
        )

    def zoom_key(self):
        factor = 1.1
        cx = self.canvas.winfo_width() / 2
        cy = self.canvas.winfo_height() / 2
        self.zoom_at(cx, cy, factor)

    def open_file(self):
        path = filedialog.askopenfilename(
            title="Wybierz plik DICOM",
            filetypes=[("DICOM files", "*.dcm"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            ds = pydicom.dcmread(path, force=True)
        except Exception as ex:
            messagebox.showerror("Błąd", f"Nie udało się wczytać pliku:\n{ex}")
            return

        self.dataset = ds
        self.status.set(f"Wczytano: {path}")
        self.load_frames(ds)
        self.populate_metadata(ds)
        self.frame_index = 0
        self.zoom = 1.0
        self.offset = np.array([0.0, 0.0])

        # Pokaż info o typie danych w statusie (min/max/dtype)
        if self.original_frames:
            arr0 = self.original_frames[0]
            mn, mx = float(np.nanmin(arr0)), float(np.nanmax(arr0))
            dtype = arr0.dtype
            bits_stored = ds.get("BitsStored", "N/A")
            self.status.set(f"Wczytano: {path} | dtype:{dtype} min:{mn:.1f} max:{mx:.1f} BitsStored:{bits_stored}")
        self.render()

    def load_frames(self, ds):
        self.frames = []
        self.original_frames = []

        # Multi-frame w obrębie jednego Dataset
        if hasattr(ds, "NumberOfFrames") and ds.NumberOfFrames:
            arr = ds.pixel_array  # shape (N, H, W) lub (N,H,W,3)
            for f in arr:
                img8, orig = self.prepare_image_frame(f, ds)
                self.frames.append(img8)
                self.original_frames.append(orig)
        else:
            # Single frame
            arr = ds.pixel_array
            img8, orig = self.prepare_image_frame(arr, ds)
            self.frames.append(img8)
            self.original_frames.append(orig)

    def open_folder(self):
        folder = filedialog.askdirectory(title="Wybierz folder z plikami DICOM")
        if not folder:
            return

        files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".dcm")]
        if not files:
            messagebox.showerror("Błąd", "Brak plików DICOM w tym folderze.")
            return

        datasets = []
        for f in files:
            try:
                ds = pydicom.dcmread(f, force=True)
                datasets.append(ds)
            except Exception as ex:
                print("Nie udało się wczytać:", f, ex)

        if not datasets:
            messagebox.showerror("Błąd", "Nie udało się wczytać żadnego pliku.")
            return

        # Sortowanie
        def sort_key(ds):
            if hasattr(ds, "InstanceNumber"):
                try:
                    return int(ds.InstanceNumber)
                except Exception:
                    return 0
            if hasattr(ds, "ImagePositionPatient"):
                try:
                    return float(ds.ImagePositionPatient[2])
                except Exception:
                    return 0
            return 0

        datasets.sort(key=sort_key)

        self.frames = []
        self.original_frames = []

        # Tworzenie list klatek
        for ds in datasets:
            img8, orig = self.prepare_image_frame(ds.pixel_array, ds)
            self.frames.append(img8)
            self.original_frames.append(orig)

        self.dataset = datasets[0]
        self.frame_index = 0
        self.zoom = 1.0
        self.offset = np.array([0.0, 0.0])

        self.populate_metadata(self.dataset)

        # Pokaż info o pierwszej ramce
        if self.original_frames:
            arr0 = self.original_frames[0]
            mn, mx = float(np.nanmin(arr0)), float(np.nanmax(arr0))
            dtype = arr0.dtype
            bits_stored = self.dataset.get("BitsStored", "N/A")
            self.status.set(f"Wczytano serię: {len(self.frames)} | dtype:{dtype} min:{mn:.1f} max:{mx:.1f} BitsStored:{bits_stored}")

        self.render()

    def prepare_image_frame(self, arr, ds):
        """
        Zwraca (img8, original)
        - original: float32 - ORYGINALNE wartości pikseli, bez niepoprawnego rescale dla RTG itp.
        - img8: uint8 wersja do wyświetlania (windowing / min-max)
        """
        modality = getattr(ds, "Modality", "").upper()

        # Przyjmujemy arr jako ndarray z wartościami surowymi (np. uint16)
        # Dla CT: stosujemy RescaleSlope/Intercept -> HU
        if modality == "CT":
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            original = arr.astype(np.float32) * slope + intercept
        else:
            # Dla innych modality używamy surowych wartości piksela (nie stosujemy rescale)
            original = arr.astype(np.float32)

        # Tworzymy wersję 8-bit do wyświetlania
        if arr.ndim == 3 and arr.shape[-1] == 3:
            # kolorowy (RGB)
            img8 = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            # grayscale: użyj WindowCenter/Width jeżeli są, inaczej min-max z original
            window_center = getattr(ds, "WindowCenter", None)
            window_width = getattr(ds, "WindowWidth", None)

            arr_float = original
            if window_center is not None and window_width is not None:
                # Window może być MultiValue - wybierz pierwszy
                wc = window_center[0] if isinstance(window_center, (list, tuple, pydicom.multival.MultiValue)) else float(window_center)
                ww = window_width[0] if isinstance(window_width, (list, tuple, pydicom.multival.MultiValue)) else float(window_width)
                low = wc - ww / 2.0
                high = wc + ww / 2.0
                arr_clipped = np.clip(arr_float, low, high)
                # unikamy dzielenia przez zero
                denom = ww if abs(ww) > 1e-6 else 1.0
                img8 = ((arr_clipped - low) / denom * 255.0).astype(np.uint8)
            else:
                mn, mx = np.nanmin(arr_float), np.nanmax(arr_float)
                if mx - mn < 1e-6:
                    img8 = np.zeros_like(arr_float, dtype=np.uint8)
                else:
                    img8 = ((arr_float - mn) / (mx - mn) * 255.0).astype(np.uint8)

        return img8, original

    def populate_metadata(self, ds):
        # Wyczyść
        for i in self.meta_tree.get_children():
            self.meta_tree.delete(i)

        def add(tag, value):
            if value is None or (isinstance(value, str) and not value.strip()):
                return
            self.meta_tree.insert("", "end", values=(tag, str(value)))

        # Wybrane atrybuty
        add("PatientName", getattr(ds, "PatientName", None))
        add("PatientID", getattr(ds, "PatientID", None))
        add("StudyDate", getattr(ds, "StudyDate", None))
        add("Modality", getattr(ds, "Modality", None))
        add("Rows", getattr(ds, "Rows", None))
        add("Columns", getattr(ds, "Columns", None))
        add("PixelSpacing", getattr(ds, "PixelSpacing", None))
        add("SliceThickness", getattr(ds, "SliceThickness", None))
        add("BitsAllocated", getattr(ds, "BitsAllocated", None))
        add("PhotometricInterpretation", getattr(ds, "PhotometricInterpretation", None))
        add("RescaleSlope", getattr(ds, "RescaleSlope", None))
        add("RescaleIntercept", getattr(ds, "RescaleIntercept", None))
        add("WindowCenter", getattr(ds, "WindowCenter", None))
        add("WindowWidth", getattr(ds, "WindowWidth", None))
        add("NumberOfFrames", getattr(ds, "NumberOfFrames", None))
        add("SliceLocation", getattr(ds, "SliceLocation", None))
        add("ImagePositionPatient", getattr(ds, "ImagePositionPatient", None))
        add("ImageOrientationPatient", getattr(ds, "ImageOrientationPatient", None))

        # Dodatkowo: wypisz wszystkie niepuste metadane (pomijamy PixelData)
        for elem in ds:
            name = elem.keyword if elem.keyword else elem.name
            if name in ("PixelData",):
                continue
            val = elem.value
            try:
                s = str(val)
            except Exception:
                s = "<unprintable>"
            if s and s.strip():
                self.meta_tree.insert("", "end", values=(name, s))

    def change_frame(self, delta):
        if not self.frames:
            return
        self.frame_index = (self.frame_index + delta) % len(self.frames)
        self.render()

    def toggle_pixel_overlay(self):
        self.pixel_overlay = not self.pixel_overlay
        self.render()

    def on_drag_start(self, event):
        self.is_dragging = True
        self.drag_start = np.array([event.x, event.y])

    def on_drag_move(self, event):
        if not self.is_dragging:
            return
        cur = np.array([event.x, event.y])
        delta_screen = cur - self.drag_start
        self.drag_start = cur
        # Przekształć przesunięcie ekranu na przesunięcie w przestrzeni obrazu (piksele obrazu)
        self.offset -= delta_screen / self.zoom
        self.render()

    def on_drag_end(self, event):
        self.is_dragging = False
        self.drag_start = None

    def on_mouse_wheel(self, event):
        # Windows/Mac: event.delta > 0 zoom in, < 0 zoom out
        factor = 1.1 if event.delta > 0 else 1/1.1
        self.zoom_at(event.x, event.y, factor)

    def on_mouse_wheel_linux(self, event):
        factor = 1.1 if event.num == 4 else 1/1.1
        # Na Linuxie event.x/event.y dostępne
        self.zoom_at(event.x, event.y, factor)

    def zoom_at(self, x, y, factor):
        old_zoom = self.zoom
        new_zoom = np.clip(old_zoom * factor, 0.1, 50.0)
        if new_zoom == old_zoom:
            return
        # Utrzymaj punkt (x,y) stabilny: oblicz jego pozycję w obrazie przed/po
        cx, cy = self.canvas.winfo_width() / 2.0, self.canvas.winfo_height() / 2.0
        screen_vec = np.array([x - cx, y - cy])
        image_pos_before = screen_vec / old_zoom + self.offset
        image_pos_after = screen_vec / new_zoom + self.offset
        # Korekta offset, żeby image_pos_after == image_pos_before
        self.offset += (image_pos_before - image_pos_after)
        self.zoom = new_zoom
        self.render()

    def render(self):
        self.canvas.delete("all")
        if not self.frames:
            return

        img = self.frames[self.frame_index]
        h, w = img.shape[:2]

        # Render obrazu z zoomem i przesunięciem
        cx, cy = self.canvas.winfo_width() / 2.0, self.canvas.winfo_height() / 2.0

        # Wylicz prostokąt docelowy (skala)
        disp_w = max(1, int(w * self.zoom))
        disp_h = max(1, int(h * self.zoom))

        # Skala przez PIL (render 8-bit)
        if img.ndim == 2:
            pil_img = Image.fromarray(img, mode="L")
        else:
            pil_img = Image.fromarray(img, mode="RGB")

        pil_img = pil_img.resize((disp_w, disp_h), resample=Image.NEAREST)
        self.tk_img = ImageTk.PhotoImage(pil_img)

        # Pozycjonowanie: offset w pikselach obrazu -> przesunięcie na ekranie
        x0 = cx - (w/2 - self.offset[0]) * self.zoom
        y0 = cy - (h/2 - self.offset[1]) * self.zoom

        self.canvas.create_image(x0, y0, anchor="nw", image=self.tk_img)

        # Piksel overlay przy dużym zoomie (threshold ustawiony na 15)
        if self.pixel_overlay and self.zoom >= 15.0:
            self.draw_pixel_values(self.original_frames[self.frame_index], x0, y0)

        # Status (jeśli on_mouse_hover nic nie ustawi)
        if not self.status.get().startswith("Pixel ("):
            self.status.set(f"Frame {self.frame_index+1}/{len(self.frames)} | Zoom: {self.zoom:.2f} | Offset: {self.offset[0]:.1f},{self.offset[1]:.1f} | {w}x{h}")

    def draw_pixel_values(self, img, x0, y0):
        h, w = img.shape[:2]
        pix_size = self.zoom

        # Render tylko przy zoom >= 15
        if pix_size < 15:
            return

        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()

        x_start = max(0, int((-x0) / pix_size))
        y_start = max(0, int((-y0) / pix_size))
        x_end = min(w, int((cw - x0) / pix_size) + 1)
        y_end = min(h, int((ch - y0) / pix_size) + 1)

        # Dynamiczny rozmiar czcionki dopasowany do wielkości pikseli
        font_size = max(6, int(pix_size * 0.45))

        for j in range(y_start, y_end):
            for i in range(x_start, x_end):
                sx = x0 + i * pix_size
                sy = y0 + j * pix_size

                # ramka piksela
                self.canvas.create_rectangle(
                    sx, sy, sx + pix_size, sy + pix_size, outline="#505050"
                )

                # pobranie wartości
                val = img[j, i]

                if img.ndim == 2:
                    # formatowanie tak, żeby nie robić niepotrzebnych miejsc dziesiętnych
                    if float(val).is_integer():
                        txt = f"{int(val)}"
                    else:
                        txt = f"{val:.2f}"
                else:
                    try:
                        comps = [int(v) if float(v).is_integer() else round(float(v),2) for v in val]
                        txt = ",".join(map(str, comps))
                    except Exception:
                        txt = str(val)

                # tekst wyśrodkowany
                self.canvas.create_text(
                    sx + pix_size / 2,
                    sy + pix_size / 2,
                    text=txt,
                    fill="white",
                    font=("Arial", font_size),
                    anchor="c"
                )


if __name__ == "__main__":
    app = DicomViewer()
    app.mainloop()

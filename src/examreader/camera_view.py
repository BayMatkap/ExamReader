"""Camera session controls. Only the Tk thread reads or modifies widgets."""
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from time import strftime
from tkinter import filedialog, messagebox, ttk
from uuid import UUID

import cv2
import numpy as np

from .camera import Preview, cameras
from .camera_session import CameraSession
from .capture import load_image
from .config import load_settings
from .identity import IdentityFields
from .page_regions import prepare_regions
from .page_alignment import CaptureError, detect_sheet
from .providers import build_grader, build_recognizer
from .region_editor import edit_regions
from .schemas import AnswerKey
from .storage import read_model
from .student_list import edit_identity, load_identity


def detection_copy(image):
    # Keep template coordinates while excluding dark camera bars from the median.
    corners = detect_sheet(image).corners
    mask = cv2.fillConvexPoly(np.zeros(image.shape[:2], np.uint8), np.int32(corners), 255)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = max(1, np.percentile(gray[mask > 0], 85))
    adjusted = cv2.convertScaleAbs(gray, alpha=240 / background)
    adjusted[mask == 0] = 255
    return adjusted


def propose_pages(paths, key, settings, scratch, *, use_model=False, notify=None):
    images = [load_image(path) for path in paths]
    # Search only this new session. Previous students' templates stay in their runs.
    return prepare_regions(images, key, settings.recognition, scratch, scratch,
                           notify or (lambda *_: None), lambda *args: args, always_review=True,
                           local_only=not use_model, detection_images=[detection_copy(im) for im in images])


def display(canvas, image):
    width, height = canvas.winfo_width(), canvas.winfo_height()
    h, w = image.shape[:2]
    scale = min(width / w, height / h, 1)
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    header = f"P6 {rgb.shape[1]} {rgb.shape[0]} 255\n".encode()
    canvas.image = tk.PhotoImage(master=canvas, data=header + rgb.tobytes(), format="PPM")
    canvas.delete("all")
    canvas.create_image(width // 2, height // 2, image=canvas.image)


class CameraWindow:
    def __init__(self, parent, runs, load_paper, inspect):
        self.session = CameraSession(runs)
        self.load_paper = load_paper
        self.inspect = inspect
        self.preview = self.shown = self.proposal = None
        self.checker = ThreadPoolExecutor(max_workers=1)
        self.checking = None
        self.pending = set()
        self.messages = Queue()
        self.log_path = runs / f"alanlar-{self.session.scratch.name.removeprefix('.camera-')}.log"
        self.rotation = 0
        self.window = window = tk.Toplevel(parent)
        window.title("ExamReader · Kamera oturumu")
        window.geometry(f"{min(1140, window.winfo_screenwidth()-50)}x{min(760, window.winfo_screenheight()-95)}")
        window.minsize(850, 550)
        window.protocol("WM_DELETE_WINDOW", self.close)
        window.transient(parent)
        window.grab_set()
        self.body = body = ttk.Frame(window, padding=14)
        body.pack(fill="both", expand=True)
        self.top = top = ttk.Frame(body)
        top.pack(fill="x", pady=(0, 8))
        self.device = ttk.Combobox(top, state="readonly", width=38)
        self.device.pack(side="left")
        self.device.bind("<<ComboboxSelected>>", lambda _: self.disconnect())
        ttk.Button(top, text="Yenile", command=self.refresh_devices).pack(side="left", padx=4)
        ttk.Button(top, text="Kamerayı aç", command=self.connect).pack(side="left")
        ttk.Button(top, text="90° döndür", command=self.rotate).pack(side="left", padx=4)
        self.camera_status = ttk.Label(top)
        self.camera_status.pack(side="left", padx=6)
        self.finish_button = ttk.Button(top, text="Çekimi bitir", command=self.finish)
        self.finish_button.pack(side="right")

        self.left = left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self.title = ttk.Label(left, font=("Segoe UI", 14, "bold"))
        self.title.pack(anchor="w", pady=5)
        self.live = tk.Canvas(left, width=320, height=200, bg="#182b31", highlightthickness=0)
        self.live.pack(fill="both", expand=True)
        controls = ttk.Frame(left)
        controls.pack(fill="x", pady=8)
        self.shoot = ttk.Button(controls, text="Çek", command=self.capture)
        self.shoot.pack(side="left", ipadx=12)
        self.retake = ttk.Button(controls, text="Seçili sayfayı yeniden çek",
                                 command=lambda: self.capture(replace=True))
        self.retake.pack(side="left", padx=4)
        self.remove = ttk.Button(controls, text="Son sayfayı çıkar", command=self.remove_page)
        self.remove.pack(side="left")
        self.confirm = ttk.Button(controls, command=self.approve)
        self.confirm.pack(side="right")

        right = ttk.Frame(body, width=455)
        right.pack(side="right", fill="both", expand=True)
        self.setup = setup = ttk.LabelFrame(right, text="Oturum ayarları", padding=10)
        setup.pack(fill="x")
        self.key_file = self.file_row("Cevap anahtarı", "*.json")
        self.config_file = self.file_row("Sağlayıcı ayarları", "*.toml")
        self.automatic = tk.BooleanVar(window, True)
        self.use_model = tk.BooleanVar(window, False)
        ttk.Checkbutton(setup, text="Boş sayfaları alan önerisi için seçili modele gönder",
                        variable=self.use_model).pack(anchor="w", pady=4)
        modes = ttk.Frame(setup)
        modes.pack(fill="x", pady=6)
        for label, value in (("Otomatik kimlik okuma", True), ("Elle giriş", False)):
            ttk.Radiobutton(modes, text=label, variable=self.automatic, value=value).pack(side="left", padx=5)
        self.status = ttk.Label(right, text="Boş sayfaları sınav sırasıyla çekin.", wraplength=440)
        self.status.pack(anchor="w", pady=6)
        self.review = review = ttk.LabelFrame(right, text="Çekilen sayfalar", padding=6)
        review.pack(fill="both", expand=True)
        self.pages = tk.Listbox(review, width=12, height=5, exportselection=False)
        self.pages.pack(side="left", fill="y")
        self.pages.bind("<<ListboxSelect>>", lambda _: self.show_page())
        self.picture = tk.Canvas(review, bg="#e6ecee", width=260, height=115, highlightthickness=0)
        self.picture.pack(side="right", fill="both", expand=True, padx=(6, 0))
        self.picture.bind("<Configure>", lambda _: self.show_page())
        self.form = ttk.LabelFrame(right, text="Öğrenci bilgileri", padding=6)
        self.entries = {}
        for name, label, width in (("full_name", "Ad soyad", 21), ("class_name", "Sınıf", 9),
                                   ("student_number", "Numara", 10)):
            group = ttk.Frame(self.form)
            group.pack(side="left", padx=4, fill="x", expand=True)
            ttk.Label(group, text=label).pack(anchor="w")
            self.entries[name] = ttk.Entry(group, width=width)
            self.entries[name].pack(fill="x")
        self.results = ttk.LabelFrame(right, text="Oturum sonuçları", padding=6)
        self.build_results()
        self.refresh_devices()
        self.update_pages()
        self.poll()

    def file_row(self, title, pattern):
        row = ttk.Frame(self.setup)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=title, width=17).pack(side="left")
        field = ttk.Entry(row, width=27)
        field.pack(side="left", fill="x", expand=True)

        def choose():
            path = filedialog.askopenfilename(parent=self.window, title=title, filetypes=[(title, pattern)])
            if path:
                field.delete(0, "end")
                field.insert(0, path)

        ttk.Button(row, text="Seç…", width=6, command=choose).pack(side="left", padx=4)
        return field

    def build_results(self):
        bar = ttk.Frame(self.results)
        bar.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Button(bar, text="Kimliği düzenle", command=lambda: self.selected(True)).pack(side="left")
        ttk.Button(bar, text="Kâğıdı aç", command=self.selected).pack(side="right")
        columns = ("Sıra", "Ad soyad", "Sınıf", "Numara", "Kimlik", "Durum", "Not")
        self.table = ttk.Treeview(self.results, columns=columns, show="headings", height=6, selectmode="browse")
        for name, width in zip(columns, (35, 102, 44, 56, 52, 102, 58), strict=True):
            self.table.heading(name, text=name)
            self.table.column(name, width=width, minwidth=32)
        scroll = ttk.Scrollbar(self.results, command=self.table.yview)
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(fill="both", expand=True)
        self.table.bind("<Double-1>", lambda _: self.selected())

    def refresh_devices(self):
        self.disconnect()
        try:
            self.devices = cameras()
        except (ImportError, RuntimeError, OSError, NotImplementedError):
            self.devices = []
        self.device.set("")
        labels = []
        for index, device in enumerate(self.devices, 1):
            backend = "DirectShow" if device.backend == cv2.CAP_DSHOW else "Media Foundation"
            labels.append(f"{index}. {device.name} · {backend}")
        self.device.configure(values=labels)
        if self.devices:
            self.device.current(0)
        else:
            self.camera_status.configure(text="Kamera bulunamadı. Yenileyin.")

    def disconnect(self):
        if self.preview:
            self.preview.stop()
        self.preview = self.shown = None
        self.live.delete("all")
        self.camera_status.configure(text="Kamera kapalı")
        self.update_controls()

    def connect(self):
        if self.device.current() < 0:
            self.refresh_devices()
            return
        self.disconnect()
        self.preview = Preview(self.devices[self.device.current()])
        self.camera_status.configure(text="Bağlanıyor…")

    def rotate(self):
        self.rotation = (self.rotation + 1) % 4
        self.shown = None
        self.update_controls()

    def poll(self):
        if self.preview:
            frame = self.preview.current()
            if self.preview.stopped.is_set():
                error = self.preview.error
                self.disconnect()
                self.camera_status.configure(text=error)
            elif frame is not None:
                if self.rotation:
                    frame = cv2.rotate(frame, self.rotation - 1)
                self.shown = frame
                display(self.live, frame)
                self.camera_status.configure(text=f"Canlı · {frame.shape[1]} × {frame.shape[0]}")
                self.update_controls()
        self.flush_messages()
        if self.proposal and self.proposal.done():
            self.review_regions()
        if self.checking and self.checking.done():
            self.capture_completed()
        while True:
            try:
                event = self.session.events.get_nowait()
            except Empty:
                break
            self.handle_event(*event)
        self.timer = self.window.after(65, self.poll)

    def update_controls(self):
        if self.checking:
            for button in (self.shoot, self.retake, self.remove, self.confirm, self.finish_button):
                button.state(["disabled"])
            return
        count = len(self.session.pages)
        full = self.session.layout and count == len(self.session.layout.pages)
        ready = self.shown is not None and not self.proposal
        self.shoot.state(["!disabled" if ready and not full else "disabled"])
        self.retake.state(["!disabled" if ready and count else "disabled"])
        self.remove.state(["!disabled" if count and not self.proposal else "disabled"])
        enabled = full if self.session.layout else count and not self.proposal
        self.confirm.state(["!disabled" if enabled else "disabled"])
        self.finish_button.state(["!disabled" if self.session.layout and not count else "disabled"])

    def update_pages(self, selected=None):
        count = len(self.session.pages)
        if self.session.layout:
            total = len(self.session.layout.pages)
            progress = f"Sayfa {count+1}/{total}" if count < total else f"{total} sayfa hazır"
            self.title.configure(text=f"{len(self.session.jobs)+1}. kâğıt  ·  {progress}")
            self.confirm.configure(text="Öğrenciyi tamamla")
        else:
            self.title.configure(text=f"Boş örnek  ·  Sayfa {count+1}")
            self.confirm.configure(text="Alanları tanıt")
        self.pages.delete(0, "end")
        for index in range(count):
            self.pages.insert("end", f"Sayfa {index+1}")
        if count:
            index = count-1 if selected is None else selected
            self.pages.selection_set(index)
            self.pages.see(index)
        self.show_page()
        self.update_controls()

    def show_page(self):
        self.picture.delete("all")
        if self.pages.curselection():
            path = self.session.pages[self.pages.curselection()[0]]
            display(self.picture, load_image(path))

    def capture(self, replace=False):
        if self.shown is None or not self.preview or self.preview.current() is None:
            return
        if replace and not self.pages.curselection():
            return
        self.replacing = self.pages.curselection()[0] if replace else None
        self.page_number = self.replacing + 1 if replace else len(self.session.pages) + 1
        self.title.configure(text=f"Sayfa {self.page_number} · Kontrol ediliyor…")
        self.checking = self.checker.submit(self.session.capture, self.shown, self.replacing)
        self.update_controls()

    def capture_completed(self):
        try:
            self.checking.result()
        except CaptureError as exc:
            messagebox.showwarning(f"Sayfa {self.page_number} · Yeniden çekin", str(exc), parent=self.window)
        except (ValueError, OSError, cv2.error):
            messagebox.showerror("Çekim", "Sayfa kaydedilemedi.", parent=self.window)
        finally:
            self.checking = None
            self.shown = None
            self.update_pages(self.replacing)

    def remove_page(self):
        self.session.remove_last()
        self.update_pages()

    def approve(self):
        if self.session.layout is None:
            self.prepare()
            return
        try:
            fields = IdentityFields(**{k: entry.get().strip() or None for k, entry in self.entries.items()})
            job = self.session.approve(fields)
        except ValueError:
            messagebox.showerror("Kâğıt", "Sayfaları ve kimlik alanlarını kontrol edin.", parent=self.window)
            return
        self.pending.add(job.run_id)
        self.table.insert("", "end", iid=str(job.run_id), values=(
            job.number, fields.full_name or "", fields.class_name or "", fields.student_number or "",
            "…", "Sırada", "—"))
        self.table.see(str(job.run_id))
        for entry in self.entries.values():
            entry.delete(0, "end")
        self.shown = None
        self.update_pages()

    def flush_messages(self):
        while not self.messages.empty():
            message = self.messages.get_nowait()
            self.status.configure(text=message)
            try:
                with self.log_path.open("a", encoding="utf-8") as log:
                    log.write(f"{strftime('%H:%M:%S')}  {message}\n")
            except OSError:
                self.status.configure(text="Alan günlüğü yazılamadı.")

    def prepare(self):
        try:
            self.key = read_model(Path(self.key_file.get().strip()), AnswerKey)
            self.settings = load_settings(Path(self.config_file.get().strip()))
            build_recognizer(self.settings.recognition)
            build_grader(self.settings.grading)
        except (ValueError, OSError):
            messagebox.showerror("Kurulum", "Cevap anahtarını, sağlayıcı ayarlarını ve erişim bilgilerini kontrol edin.",
                                 parent=self.window)
            return
        self.mode = self.automatic.get()
        self.setup.pack_forget()
        self.status.configure(text="Sayfa bölgeleri hazırlanıyor…")
        use_model = self.use_model.get()
        method = self.settings.recognition.provider if use_model else "Yalnızca OpenCV"
        self.messages.put(f"Alan tespiti · {len(self.session.pages)} sayfa · {method}")
        messages = self.messages
        self.proposal = self.session.workers.submit(
            propose_pages, tuple(self.session.pages), self.key, self.settings, self.session.scratch,
            use_model=use_model, notify=lambda kind, text: messages.put(text))
        self.update_controls()

    def review_regions(self):
        try:
            args = self.proposal.result()
            self.flush_messages()
            layout = edit_regions(self.window, *args, automatic_identity=self.mode, log_path=self.log_path)
            if layout:
                self.session.set_template(args[0], layout, self.key, self.settings)
        except Exception as exc:
            self.messages.put(f"Şablon hazırlanamadı · {type(exc).__name__}")
            messagebox.showerror("Şablon", "Şablon hazırlanamadı. Sayfaları ve ayarları kontrol edin.",
                                 parent=self.window)
        finally:
            self.proposal = None
            self.window.grab_set()
            self.shown = None
        if self.session.layout:
            self.form.pack(fill="x", pady=5)
            self.results.pack(fill="both", expand=True)
            mode = "Otomatik kimlik" if self.mode else "Elle giriş"
            self.status.configure(text=f"{mode} · {self.settings.recognition.provider} / {self.settings.grading.provider}")
        else:
            self.setup.pack(before=self.status, fill="x")
            self.status.configure(text="Boş sayfaları kontrol edip alanları tanıtın.")
        self.update_pages()

    def show_identity(self, record):
        fields = record.fields
        for column, value in (("Ad soyad", fields.full_name), ("Sınıf", fields.class_name),
                              ("Numara", fields.student_number), ("Kimlik", "İncele" if fields.needs_review else "Tam")):
            self.table.set(str(record.run_id), column, value or "—")

    def handle_event(self, run_id, kind, value):
        row = str(run_id)
        if kind == "identity":
            if value.run_id == run_id:
                self.show_identity(value)
            return
        if kind == "stage":
            self.table.set(row, "Durum", value)
            return
        self.pending.discard(run_id)
        if kind == "done" and value.run_id == run_id:
            status = f"İncele ({value.pending})" if value.pending else "Tamamlandı"
            if value.total is not None:
                self.table.set(row, "Not", f"{value.total}/{value.maximum}")
        else:
            status = f"Hata · {value}" if kind == "failed" else "Kayıt uyuşmuyor"
        self.table.set(row, "Durum", status)
        if self.session.finished:
            self.show_progress()

    def selected(self, edit=False):
        if not self.table.selection():
            return
        run_id = UUID(self.table.selection()[0])
        job = self.session.jobs[run_id]
        if run_id in self.pending and (not edit or self.table.set(str(run_id), "Kimlik") == "…"):
            messagebox.showinfo("Kâğıt", "Bu kayıt henüz hazırlanıyor.", parent=self.window)
            return
        try:
            paper = self.load_paper(job.output)
            if paper.alignment.run_id != run_id:
                raise ValueError("Kayıt uyuşmuyor.")
            if edit:
                edit_identity(self.window, paper)
                self.show_identity(load_identity(paper))
            else:
                self.inspect(job.output)
        except (OSError, ValueError):
            messagebox.showerror("Kâğıt", "Kayıt açılamadı.", parent=self.window)
        finally:
            self.window.grab_set()

    def show_progress(self):
        self.status.configure(text=f"Çekim bitti · {len(self.session.jobs)} kâğıt · {len(self.pending)} işlem bekliyor")

    def finish(self):
        self.session.finish()
        self.disconnect()
        for widget in (self.top, self.left, self.review, self.form):
            widget.pack_forget()
        self.show_progress()

    def close(self):
        if self.proposal or self.pending or self.checking:
            messagebox.showinfo("Oturum", "Devam eden işlemlerin tamamlanmasını bekleyin.", parent=self.window)
            return
        if self.session.pages and not messagebox.askyesno(
                "Oturumu kapat", "Onaylanmamış sayfalar silinsin mi?", parent=self.window):
            return
        self.window.after_cancel(self.timer)
        self.disconnect()
        self.checker.shutdown()
        self.session.close()
        self.window.destroy()

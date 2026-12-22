"""Desktop paper processing and inspection."""
import base64
import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import cv2

from .capture import load_image
from .camera_view import CameraWindow
from .student_list import show_students
from .segmentation import preview
from .schemas import Alignment, Layout, Readings, Report, Segments
from .storage import artifact, read_model


class PaperView:
    def __init__(self, folder):
        self.folder = folder
        self.alignment = read_model(artifact(folder, "alignment.json"), Alignment)
        self.layout = read_model(artifact(folder, "template/layout.json"), Layout)
        if self.layout.exam_id != self.alignment.exam_id:
            raise ValueError("Şablon sınav kimliği uyuşmuyor.")
        self.segments = self.optional("segments/segments.json", Segments)
        self.readings = self.optional("recognition/readings.json", Readings)
        self.reports = {}
        paths = sorted(folder.glob("*/result.json"), key=lambda p: p.stat().st_mtime_ns)
        for path in paths:
            self.reports[path.parent.name] = self.optional(path.relative_to(folder), Report)

    def optional(self, name, model):
        path = artifact(self.folder, str(name))
        if not path.exists():
            return None
        item = read_model(path, model)
        if (item.run_id, item.exam_id) != (self.alignment.run_id, self.alignment.exam_id):
            raise ValueError("Dosya başka bir kâğıda ait.")
        return item

    def question(self, index, attempt):
        question = self.layout.questions[index]
        def find(document):
            if document:
                return next((q for q in document.questions if q.question_id == question.id), None)
            return None

        crops = find(self.segments)
        reading = find(self.readings)
        report = self.reports.get(attempt)
        grade = find(report)
        pictures = {}
        if crops:
            for source in crops.sources:
                pictures[f"Cevap bölgesi · {source.id}"] = source.image
        notes = []
        pages = {r.page_id for r in question.answers}
        for index, page in enumerate(self.alignment.pages):
            if page.page_id in pages:
                if page.aligned:
                    pictures[f"Hizalanmış sayfa · {page.page_id}"] = page.aligned
                pictures[f"Orijinal sayfa · {page.page_id}"] = page.original
                pictures[f"Boş form · {page.page_id}"] = f"template/blank-{index}.png"
                pictures[f"Bölge sınırları · {page.page_id}"] = page.aligned or f"template/blank-{index}.png"
                if page.error:
                    notes.append(f"Hizalama · {page.error}")
        if crops and crops.error:
            notes.append(f"Bölge çıkarma · {crops.error}")
        notes.append("OKUNAN CEVAP")
        if reading and reading.transcript:
            transcript = reading.transcript
            notes.append(transcript.text or "(Boş cevap)")
            if transcript.model_confidence is not None:
                notes.append(f"Modelin okuma güveni: %{100 * transcript.model_confidence:.1f}")
            notes.extend(f"{d.region_id} · {d.excerpt} — {d.reason}" for d in transcript.doubts)
        else:
            notes.append(reading.error if reading else "Tanıma sonucu bekleniyor.")
        if self.readings:
            notes.append(f"{self.readings.provider} / {self.readings.model}")
        notes.append("PUANLAMA")
        if grade:
            notes.append(f"{grade.score} / {grade.maximum}" if grade.score is not None else "Öğretmen incelemesi")
            notes.append(grade.reason)
            notes.extend(f"{a.criterion_id} · {a.score} puan\n{a.reason}" for a in grade.awards)
            notes.append(f"{report.provider} / {report.model}")
        else:
            notes.append("Puanlama sonucu bekleniyor.")
        events = []
        for stage in filter(None, ["recognition", attempt]):
            path = artifact(self.folder, f"{stage}/events.jsonl")
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    event = json.loads(line)
                    if event["question_id"] == question.id:
                        name = "Tanıma" if stage == "recognition" else "Puanlama"
                        events.append(f"{name} · deneme {event['attempt']} · {event['elapsed_seconds']:.1f} sn · "
                                      f"{event['error'] or 'Başarılı'}")
        if events:
            notes.extend(["İŞLEM KAYDI", "\n".join(events)])
        return pictures, notes


class Viewer:
    def __init__(self, window):
        self.window = window
        self.paper = None
        self.pictures = {}
        window.title("ExamReader · Sınav inceleme")
        window.geometry("1080x680")
        window.minsize(720, 480)
        outer = ttk.Frame(window, padding=18)
        outer.pack(fill="both", expand=True)
        head = ttk.Frame(outer)
        head.pack(fill="x")
        self.title = ttk.Label(head, text="Sınav inceleme", font=("Segoe UI", 18, "bold"))
        self.title.pack(side="left")
        self.new_button = ttk.Button(head, text="Yeni kâğıt işle", command=self.new_session)
        self.new_button.pack(side="right")
        self.students_button = ttk.Button(head, text="Öğrenci sonuçları",
                                         command=lambda: show_students(self, Path("runs").resolve(), PaperView))
        self.students_button.pack(side="right", padx=4)
        self.open_button = ttk.Button(head, text="Kâğıt klasörü aç", command=self.choose)
        self.open_button.pack(side="right", padx=6)
        ttk.Button(head, text="Yenile", command=self.refresh).pack(side="right", padx=8)
        self.summary = ttk.Label(outer, text="Yeni bir öğrenci kâğıdı seçin veya kayıtlı bir çalışmayı açın.")
        self.summary.pack(anchor="w", pady=(6, 14))
        bar = ttk.Frame(outer)
        bar.pack(fill="x")
        self.question = self.combo(bar, "Soru", 12, self.render)
        self.attempt = self.combo(bar, "Puanlama denemesi", 22, self.render)
        self.image_choice = self.combo(bar, "Görüntü", 28, self.show_image)
        self.running = False
        body = ttk.Panedwindow(outer, orient="horizontal")
        body.pack(fill="both", expand=True, pady=(14, 0))
        self.canvas = tk.Canvas(body, bg="#e9e8e3", highlightthickness=0)
        self.details = ScrolledText(body, wrap="word", width=35, padx=15, pady=14,
                                   font=("Segoe UI", 11), relief="flat", state="disabled")
        self.details.tag_configure("heading", foreground="#176853", font=("Segoe UI", 10, "bold"))
        body.add(self.canvas, weight=3)
        body.add(self.details, weight=2)
        self.preview = None
        self.canvas.bind("<Configure>", self.paint)

    def combo(self, bar, label, width, action):
        frame = ttk.Frame(bar)
        frame.pack(side="left", padx=(0, 14))
        ttk.Label(frame, text=label).pack(anchor="w")
        box = ttk.Combobox(frame, state="readonly", width=width)
        box.pack()
        box.bind("<<ComboboxSelected>>", lambda _: action())
        return box

    def choose(self):
        path = filedialog.askdirectory(parent=self.window, title="Kâğıt çalışma klasörü")
        if path:
            self.open(Path(path))

    def refresh(self):
        if self.paper:
            self.open(self.paper.folder)

    def new_session(self):
        def inspect(folder):
            detail = tk.Toplevel(self.window)
            paper_view = Viewer(detail)
            for button in (paper_view.new_button, paper_view.students_button, paper_view.open_button):
                button.pack_forget()
            paper_view.open(folder)
            detail.grab_set()
            self.window.wait_window(detail)

        try:
            session = CameraWindow(self.window, Path("runs").resolve(), PaperView, inspect)
        except OSError:
            messagebox.showerror("Oturum", "Çalışma dizini oluşturulamadı.", parent=self.window)
            return
        self.window.protocol("WM_DELETE_WINDOW", session.close)
        self.window.wait_window(session.window)
        self.window.protocol("WM_DELETE_WINDOW", self.window.destroy)

    def open(self, path):
        try:
            paper = PaperView(path)
        except (ValueError, OSError):
            messagebox.showerror("Kâğıt açılamadı", "Çalışma klasörü eksik veya dosyaları uyuşmuyor.", parent=self.window)
            return
        index = self.question.current() if self.paper and self.paper.folder == path else 0
        self.paper = paper
        self.title.configure(text=paper.layout.exam_id)
        self.question.configure(values=[q.id for q in paper.layout.questions])
        self.question.current(max(index, 0))
        attempts = list(paper.reports) or ["Henüz yok"]
        self.attempt.configure(values=attempts)
        self.attempt.current(len(attempts)-1)
        self.render()

    def render(self):
        if not self.paper:
            return
        report = self.paper.reports.get(self.attempt.get())
        summary = self.paper.folder.name
        if report:
            score = f"{report.total} / {report.maximum}" if report.total is not None else "İnceleme bekliyor"
            summary += f"    ·    Toplam {score}    ·    {report.pending} soru incelemede"
        self.summary.configure(text=summary)
        try:
            self.pictures, notes = self.paper.question(self.question.current(), self.attempt.get() if report else None)
        except (OSError, ValueError, KeyError, TypeError):
            self.pictures, notes = {}, ["Çalışma kaydı okunamadı."]
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        for note in notes:
            tag = "heading" if note in {"OKUNAN CEVAP", "PUANLAMA", "İŞLEM KAYDI"} else "body"
            self.details.insert("end", note+"\n\n", tag)
        self.details.configure(state="disabled")
        self.image_choice.configure(values=list(self.pictures))
        self.image_choice.set(next(iter(self.pictures), ""))
        self.show_image()

    def show_image(self):
        self.preview = None
        reference = self.pictures.get(self.image_choice.get())
        if reference:
            try:
                self.preview = load_image(artifact(self.paper.folder, reference))
                choice = self.image_choice.get()
                if choice.startswith("Bölge sınırları · "):
                    self.preview = preview(self.paper.layout, choice.split(" · ", 1)[1], self.preview)
            except (OSError, ValueError, cv2.error):
                pass
        self.paint()

    def paint(self, event=None):
        self.canvas.delete("all")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.preview is None:
            self.canvas.create_text(w/2, h/2, text="Görüntü yok", fill="#52605a")
            return
        height, width = self.preview.shape[:2]
        scale = min(max(1,w-24)/width, max(1,h-24)/height, 1)
        resized = cv2.resize(self.preview, (max(1,int(width*scale)), max(1,int(height*scale))),
                             interpolation=cv2.INTER_AREA)
        encoded = cv2.imencode(".png", resized)[1]
        self.photo = tk.PhotoImage(data=base64.b64encode(encoded), format="png")
        self.canvas.create_image(w/2, h/2, image=self.photo)


def launch(path=None):
    window = tk.Tk()
    viewer = Viewer(window)
    if path:
        viewer.open(path)
    window.mainloop()

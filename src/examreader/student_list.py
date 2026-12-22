"""Run-backed student results, with separately editable identification fields."""
import base64
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from uuid import uuid4

import cv2

from .capture import load_image
from .identity import IdentityFields, StudentIdentity
from .storage import artifact, read_model, write_json


def load_identity(paper):
    path = paper.folder / "identity/student.json"
    if not path.is_file():
        return StudentIdentity(run_id=paper.alignment.run_id, fields=IdentityFields())
    record = read_model(path, StudentIdentity)
    if record.run_id != paper.alignment.run_id:
        raise ValueError("Kimlik kaydı başka kâğıda ait.")
    return record


def update_identity(paper, fields):
    record = load_identity(paper)
    record.fields = fields.model_copy(update={"needs_review": not fields.complete()})
    record.error = None
    folder = paper.folder / "identity"
    folder.mkdir(exist_ok=True)
    temporary = folder / f".student-{uuid4().hex}.tmp"
    try:
        write_json(temporary, record)
        temporary.replace(folder / "student.json")
    finally:
        temporary.unlink(missing_ok=True)


def result_values(paper):
    fields = load_identity(paper).fields
    report = next(reversed(paper.reports.values()), None)
    total = len(paper.layout.questions)
    readings = paper.readings.questions if paper.readings else []
    scores = [r.transcript.model_confidence for r in readings
              if r.transcript and r.transcript.model_confidence is not None]
    clear = sum(bool(r.transcript and r.transcript.status in {"read", "blank"}) for r in readings)
    graded = sum(q.status == "graded" for q in report.questions) if report else 0
    confidence = f"%{100 * sum(scores)/len(scores):.1f} ({len(scores)}/{total})" if scores else "—"
    return (fields.full_name or "—", fields.class_name or "—", fields.student_number or "—",
            f"{report.total}/{report.maximum}" if report and report.total is not None else "Bekliyor",
            confidence, f"{clear}/{total} (%{100*clear/total:.0f})", f"{graded}/{total} (%{100*graded/total:.0f})",
            "İncele" if fields.needs_review else "Tam", paper.folder.name)


def edit_identity(parent, paper):
    record = load_identity(paper)
    window = tk.Toplevel(parent)
    window.title("Öğrenci bilgilerini doğrula")
    window.transient(parent)
    frame = ttk.Frame(window, padding=12)
    frame.pack()
    image = None
    if record.crop:
        try:
            image = load_image(artifact(paper.folder, record.crop))
        except (OSError, ValueError, cv2.error):
            pass
    if image is not None:
        h, w = image.shape[:2]
        scale = min(1, 750/w, 320/h)
        small = cv2.resize(image, (max(1,round(w*scale)), max(1,round(h*scale))))
        picture = tk.PhotoImage(master=window, data=base64.b64encode(cv2.imencode(".png", small)[1]), format="png")
        ttk.Label(frame, image=picture).grid(row=0, columnspan=2)
    else:
        ttk.Label(frame, text="Bu kâğıtta kimlik görüntüsü bulunmuyor.").grid(row=0, columnspan=2)
    entries = {}
    for row, (field, title) in enumerate((("full_name","Ad soyad"), ("class_name","Sınıf"),
                                         ("student_number","Numara")), 1):
        ttk.Label(frame, text=title).grid(row=row, column=0, sticky="w")
        entries[field] = ttk.Entry(frame, width=38)
        entries[field].insert(0, getattr(record.fields, field) or "")
        entries[field].grid(row=row, column=1, pady=4)

    def save():
        try:
            fields = IdentityFields(**{name: entry.get().strip() or None for name, entry in entries.items()})
            update_identity(paper, fields)
        except (OSError, ValueError):
            messagebox.showerror("Kimlik", "Alanları kontrol edin. Kayıt güncellenemedi.", parent=window)
            return
        window.destroy()

    ttk.Button(frame, text="Kaydet", command=save).grid(row=4, column=1, sticky="e")
    window.grab_set()
    parent.wait_window(window)


def show_students(viewer, root: Path, load_paper):
    window = tk.Toplevel(viewer.window)
    window.title("Öğrenci sonuçları")
    columns = ("Ad soyad", "Sınıf", "Numara", "Not", "Model okuma güveni", "Net okuma",
               "Puanlanan", "Kimlik", "Çalışma")
    table = ttk.Frame(window)
    table.pack(fill="both", expand=True)
    table.rowconfigure(0, weight=1)
    table.columnconfigure(0, weight=1)
    tree = ttk.Treeview(table, columns=columns, show="headings", selectmode="browse")
    for column, width in zip(columns, (160,60,80,90,150,85,85,70,225), strict=True):
        tree.heading(column, text=column)
        tree.column(column, width=width)
    tree.grid(row=0, column=0, sticky="nsew")
    horizontal = ttk.Scrollbar(table, orient="horizontal", command=tree.xview)
    horizontal.grid(row=1, column=0, sticky="ew")
    vertical = ttk.Scrollbar(table, orient="vertical", command=tree.yview)
    vertical.grid(row=0, column=1, sticky="ns")
    tree.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
    papers = {}
    status = ttk.Label(window)
    status.pack(anchor="w")

    def refresh():
        papers.clear()
        for item in tree.get_children():
            tree.delete(item)
        skipped = 0
        for manifest in sorted(root.glob("*/alignment.json"), reverse=True):
            try:
                paper = load_paper(manifest.parent)
                values = result_values(paper)
            except (OSError, ValueError):
                skipped += 1
                continue
            papers[tree.insert("", "end", values=values)] = paper
        status.configure(text=f"{len(papers)} kâğıt · Okuma güveni, modelin bildirdiği soru yüzdelerinin ortalamasıdır."
                         + (f" Okunamayan kayıt: {skipped}" if skipped else ""))

    def selected(edit=False):
        if not tree.selection():
            return
        paper = papers[tree.selection()[0]]
        if viewer.running and viewer.paper and viewer.paper.folder == paper.folder:
            status.configure(text="Bu kâğıt işleniyor. Tamamlanınca Yenile düğmesine basın.")
            return
        if edit:
            edit_identity(window, paper)
            refresh()
        elif not viewer.running:
            viewer.open(paper.folder)
            window.destroy()

    bar = ttk.Frame(window)
    bar.pack(fill="x")
    ttk.Button(bar, text="Kâğıdı aç", command=selected).pack(side="left")
    ttk.Button(bar, text="Kimliği kontrol et", command=lambda: selected(True)).pack(side="left")
    ttk.Button(bar, text="Yenile", command=refresh).pack(side="right")
    tree.bind("<Double-1>", lambda _: selected())
    refresh()

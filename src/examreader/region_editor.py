"""Teacher verification of answer and first-page identity regions."""
import base64
import tkinter as tk
from tkinter import ttk

import cv2

from .page_regions import IDENTITY, layout_from_pages
from .schemas import Rect


def edit_regions(parent, images, exam_id, ids, proposed, *, automatic_identity=None, log_path=None):
    regions = dict(proposed)
    if automatic_identity is False:
        regions.pop((0, IDENTITY), None)
    window = tk.Toplevel(parent)
    window.title("Sayfa bölgelerini kontrol et")
    window.transient(parent)
    frame = ttk.Frame(window, padding=10)
    frame.pack()
    if log_path:
        ttk.Label(frame, text=f"Önerilen kutu sayısı: {len(regions)} · Günlük: runs/{log_path.name}").pack(anchor="w")
    ttk.Label(frame, text="Sayfayı ve alanı seçip fareyle çiz. Devam eden cevap için diğer sayfada aynı soruyu seç.").pack(anchor="w")
    controls = ttk.Frame(frame)
    controls.pack(fill="x")
    page = ttk.Combobox(controls, values=[f"Sayfa {n+1}" for n in range(len(images))], state="readonly", width=12)
    page.pack(side="left")
    page.current(0)
    target = ttk.Combobox(controls, state="readonly", width=26)
    target.pack(side="left", padx=4)
    canvas = tk.Canvas(frame, highlightthickness=0, cursor="crosshair")
    canvas.pack()
    status = ttk.Label(frame)
    status.pack(anchor="w")
    actions = ttk.Frame(frame)
    actions.pack(fill="x")
    result = None
    origin = None
    picture = None
    label = "Öğrenci bilgileri"

    def selection():
        return page.current(), IDENTITY if target.get() == label else target.get()

    def redraw():
        canvas.delete("box")
        h, w = images[page.current()].shape[:2]
        for (index, name), rect in regions.items():
            if index != page.current():
                continue
            color = "#784299" if name == IDENTITY else "#007340"
            x, y = rect.x * picture.width()/w, rect.y * picture.height()/h
            canvas.create_rectangle(x, y, (rect.x+rect.width)*picture.width()/w,
                                    (rect.y+rect.height)*picture.height()/h, outline=color, width=3, tags="box")
            canvas.create_text(x+3, y+2, anchor="nw", fill=color, text=label if name == IDENTITY else name,
                               font=("Segoe UI", 10, "bold"), tags="box")
        try:
            if automatic_identity and (0, IDENTITY) not in regions:
                raise ValueError("İlk sayfada öğrenci bilgileri alanını çizin.")
            layout_from_pages(images, exam_id, ids, regions)
        except ValueError as error:
            status.configure(text=str(error))
            confirm.state(["disabled"])
        else:
            status.configure(text="Kimlik alanı seçilmedi. Bilgiler sonradan girilebilir."
                             if automatic_identity is None and (0, IDENTITY) not in regions else "Alanlar hazır.")
            confirm.state(["!disabled"])

    def show_page(_event=None):
        nonlocal picture, origin
        origin = None
        index = page.current()
        options = ([label] if index == 0 and automatic_identity is not False else []) + ids
        target.configure(values=options)
        if target.get() not in options:
            target.current(0)
        image = images[index]
        h, w = image.shape[:2]
        scale = min(1, max(180, parent.winfo_screenheight()-260)/h, (parent.winfo_screenwidth()-100)/w)
        small = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
        picture = tk.PhotoImage(master=window, data=base64.b64encode(cv2.imencode(".png", small)[1]), format="png")
        canvas.configure(width=picture.width(), height=picture.height())
        canvas.delete("all")
        canvas.create_image(0, 0, image=picture, anchor="nw")
        redraw()

    def start(event):
        nonlocal origin
        origin = event.x, event.y

    def drag(event):
        canvas.delete("drag")
        if origin:
            canvas.create_rectangle(*origin, event.x, event.y, outline="#c74d00", width=2, tags="drag")

    def finish(event):
        nonlocal origin
        canvas.delete("drag")
        if origin is None:
            return
        h, w = images[page.current()].shape[:2]
        left, right = sorted(max(0,min(w,round(x*w/picture.width()))) for x in (origin[0], event.x))
        top, bottom = sorted(max(0,min(h,round(y*h/picture.height()))) for y in (origin[1], event.y))
        origin = None
        if right > left and bottom > top:
            regions[selection()] = Rect(x=left, y=top, width=right-left, height=bottom-top)
        redraw()

    def remove():
        regions.pop(selection(), None)
        redraw()

    def rotate(clockwise):
        index = page.current()
        h, w = images[index].shape[:2]
        direction = cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE
        images[index] = cv2.rotate(images[index], direction)
        for key, rect in list(regions.items()):
            if key[0] == index:
                x, y = ((h-rect.y-rect.height, rect.x) if clockwise
                        else (rect.y, w-rect.x-rect.width))
                regions[key] = Rect(x=x, y=y, width=rect.height, height=rect.width)
        show_page()

    def accept():
        nonlocal result
        result = layout_from_pages(images, exam_id, ids, regions)
        window.destroy()

    ttk.Button(controls, text="Seçili alanı kaldır", command=remove).pack(side="left")
    ttk.Button(controls, text="Sola çevir", command=lambda: rotate(False)).pack(side="left")
    ttk.Button(controls, text="Sağa çevir", command=lambda: rotate(True)).pack(side="left")
    ttk.Button(actions, text="İptal", command=window.destroy).pack(side="right")
    confirm = ttk.Button(actions, text="Alanları onayla", command=accept)
    confirm.pack(side="right", padx=4)
    canvas.bind("<Button-1>", start)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", finish)
    page.bind("<<ComboboxSelected>>", show_page)
    show_page()
    window.grab_set()
    parent.wait_window(window)
    return result

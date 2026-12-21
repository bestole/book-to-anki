"""Review the original photographs without OCR or prediction overlays.

Run with python experiments/annotate_ground_truth.py. Drag around one printed
word per marked occurrence. Use the same phrase ID across words in a phrase.
Only mark a page reviewed after checking all visible text on the primary page.
N/P switch pages, R toggles review, U undoes the last change on this page.
Select a box for E (edit), B (redraw), or Delete. Escape cancels a draft.
Zoom with +/-, right-drag to pan, press 0 to fit.
"""

import csv
from dataclasses import astuple, dataclass
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import Image, ImageTk


DATA = Path(__file__).resolve().parents[1] / "data"
BOOK = "eugenie_grandet"
PAGES = (46, 47, 50, 51, 58, 59)
WORD_FIELDS = ("book", "page", "photo_x", "photo_y", "width", "height", "text", "phrase_id")
REVIEW_FIELDS = ("book", "page", "reviewed")


@dataclass(frozen=True)
class Annotation:
    """One occurrence in original photo pixels, with exclusive right/bottom edges."""

    x: int
    y: int
    width: int
    height: int
    text: str
    phrase_id: str = ""


def read_rows(path, fields):
    """Refuse to rewrite an unrelated CSV or drop rows outside this project."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != list(fields):
            raise ValueError(f"Unexpected header in {path}")
        for book, page, *values in reader:
            if book != BOOK or int(page) not in PAGES:
                raise ValueError(f"Unexpected book or page in {path}: {book} {page}")
            yield int(page), values


def write_csv(path, fields, rows):
    """Replace the CSV only after the entire new file has been written."""
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)
    temporary.replace(path)


class GroundTruth:
    """Save confirmed edits immediately. Keep a separate undo stack on each page."""

    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.word_file = folder / "ground_truth.csv"
        self.review_file = folder / "page_reviews.csv"
        self.words = {p: [] for p in PAGES}
        self.reviewed = {p: False for p in PAGES}
        self.history = {p: [] for p in PAGES}

        if self.word_file.exists():
            for page, values in read_rows(self.word_file, WORD_FIELDS):
                x, y, width, height, text, phrase = values
                word = Annotation(int(x), int(y), int(width), int(height), text, phrase)
                self.words[page].append(word)
        if self.review_file.exists():
            for page, (status,) in read_rows(self.review_file, REVIEW_FIELDS):
                if status not in ("yes", "no"):
                    raise ValueError(f"Invalid review status on page {page}")
                self.reviewed[page] = status == "yes"
        if not self.word_file.exists():
            if any(self.reviewed.values()):
                raise ValueError("Missing ground_truth.csv for previously reviewed pages")
            self.save_words()
        if not self.review_file.exists():
            self.save_reviews()

    def save_words(self):
        rows = ((BOOK, p, *astuple(word)) for p in PAGES for word in self.words[p])
        write_csv(self.word_file, WORD_FIELDS, rows)

    def save_reviews(self):
        rows = ((BOOK, p, "yes" if self.reviewed[p] else "no") for p in PAGES)
        write_csv(self.review_file, REVIEW_FIELDS, rows)

    def update(self, page, words, reviewed=False, *, undo=False):
        previous = (self.words[page], self.reviewed[page])
        if previous == (words, reviewed):
            return
        self.words[page] = words.copy()
        self.reviewed[page] = reviewed
        try:
            # Reopen a reviewed page before an edit. Restore completion only
            # after saving the restored words when undoing that edit.
            if previous[1] and not reviewed:
                self.save_reviews()
            if previous[0] != words:
                self.save_words()
            if reviewed and not previous[1]:
                self.save_reviews()
        except OSError:
            # A review change and a box edit may touch two different files.
            # Reload whichever versions actually reached disk.
            saved = GroundTruth(self.word_file.parent)
            self.words, self.reviewed = saved.words, saved.reviewed
            raise
        if undo:
            self.history[page].pop()
        else:
            self.history[page].append(previous)

    def undo(self, page):
        if self.history[page]:
            self.update(page, *self.history[page][-1], undo=True)


def photo_box(start, end, image_size):
    """Convert two original-image points to a clipped box in either drag direction."""
    width, height = image_size
    left, right = sorted((round(start[0]), round(end[0])))
    top, bottom = sorted((round(start[1]), round(end[1])))
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if right > left and bottom > top:
        return left, top, right - left, bottom - top


class WordDialog(simpledialog.Dialog):
    """Use native text fields for French accents, punctuation and paste."""

    def __init__(self, parent, text="", phrase=""):
        self.initial = (text, phrase)
        super().__init__(parent, "Edit word" if text else "Add word")

    def body(self, frame):
        self.entries = []
        for row, label in enumerate(("Transcription", "Phrase ID (optional)")):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=6)
            entry = ttk.Entry(frame, width=28)
            entry.grid(row=row, column=1, padx=6, pady=6)
            entry.insert(0, self.initial[row])
            self.entries.append(entry)
        self.entries[0].selection_range(0, "end")
        return self.entries[0]

    def validate(self):
        text, phrase = (entry.get().strip() for entry in self.entries)
        if not text:
            messagebox.showwarning("Missing word", "Enter the printed word.", parent=self)
            return False
        self.result = text, phrase
        return True


class Annotator:
    def __init__(self, root, store):
        self.root = root
        self.store = store
        self.page = next((p for p in PAGES if not store.reviewed[p]), PAGES[0])
        root.title("Book-to-Anki · Manual word review")
        root.geometry(f"1050x{min(820, root.winfo_screenheight() - 110)}")
        root.minsize(760, 560)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(root, bg="#18222b", cursor="crosshair", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.build_sidebar()
        root.update_idletasks()  # Let Tk compute the initial canvas size before fitting.
        self.load_page(self.page)
        self.canvas.bind("<Configure>", self.render)
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        # macOS and other Tk platforms can number the secondary button differently.
        for button in (2, 3):
            self.canvas.bind(f"<ButtonPress-{button}>",
                             lambda e: self.canvas.scan_mark(e.x, e.y))
            self.canvas.bind(f"<B{button}-Motion>",
                             lambda e: self.canvas.scan_dragto(e.x, e.y, gain=1))
        root.bind("<Escape>", lambda e: self.cancel())
        root.bind("<BackSpace>", lambda e: self.delete())
        root.bind("<equal>", lambda e: self.zoom_by(1.4))

    def build_sidebar(self):
        panel = ttk.Frame(self.root, padding=16)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.columnconfigure((0, 1), weight=1)
        panel.rowconfigure(5, weight=1)

        def button(row, column, text, key, action, span=1):
            control = ttk.Button(panel, text=text, command=action)
            control.grid(row=row, column=column, columnspan=span, sticky="ew", pady=2)
            self.root.bind(f"<{key}>", lambda e: action())
            return control

        self.heading = ttk.Label(panel, font=("TkDefaultFont", 18, "bold"))
        self.heading.grid(row=0, column=0, columnspan=2, sticky="w")
        self.progress = ttk.Label(panel)
        self.progress.grid(row=1, column=0, columnspan=2, sticky="w", pady=6)
        button(2, 0, "Previous  [P]", "p", lambda: self.navigate(-1))
        button(2, 1, "Next  [N]", "n", lambda: self.navigate(1))
        button(3, 0, "Zoom out  [−]", "minus", lambda: self.zoom_by(1 / 1.4))
        button(3, 1, "Zoom in  [+]", "plus", lambda: self.zoom_by(1.4))
        button(4, 0, "Fit photograph  [0]", "0", lambda: self.zoom_by(0), 2)
        self.listbox = tk.Listbox(panel, width=32, height=6, exportselection=False)
        self.listbox.grid(row=5, column=0, columnspan=2, sticky="nsew", pady=10)
        self.listbox.bind("<<ListboxSelect>>", self.list_selection)
        self.listbox.bind("<Double-Button-1>", lambda e: self.edit())
        button(6, 0, "Edit  [E]", "e", self.edit)
        button(6, 1, "Redraw  [B]", "b", self.redraw)
        button(7, 0, "Delete  [Del]", "Delete", self.delete)
        button(7, 1, "Undo  [U]", "u", self.undo)
        self.review_button = button(8, 0, "", "r", self.toggle_review, 2)
        self.hint = ttk.Label(panel, wraplength=265, justify="left")
        self.hint.grid(row=9, column=0, columnspan=2, sticky="w", pady=(12, 0))

    def load_page(self, page):
        path = DATA / "raw" / BOOK / f"page_{page:03}.jpg"
        with Image.open(path) as original:
            self.photo = original.convert("RGB")
        self.page = page
        self.zoom = 1.0
        self.refresh()
        self.render()

    def navigate(self, step):
        page = PAGES[(PAGES.index(self.page) + step) % len(PAGES)]
        self.load_page(page)

    def refresh(self, selected=None):
        self.cancel()
        done = self.store.reviewed[self.page]
        words = self.store.words[self.page]
        self.heading.config(text=f"Page {self.page} · {'Reviewed' if done else 'Open'}")
        count = sum(self.store.reviewed.values())
        self.progress.config(text=f"{count}/{len(PAGES)} pages reviewed   ·   {len(words)} words")
        self.review_button.config(text="Reopen page  [R]" if done else "Mark reviewed  [R]")
        self.listbox.delete(0, "end")
        for i, word in enumerate(words, 1):
            phrase = f"  ·  {word.phrase_id}" if word.phrase_id else ""
            self.listbox.insert("end", f"{i}.  {word.text}{phrase}")
        self.select(selected)

    def select(self, index):
        self.listbox.selection_clear(0, "end")
        if index is not None:
            self.listbox.selection_set(index)
            self.listbox.see(index)
        self.draw_boxes()

    def selected(self):
        selection = self.listbox.curselection()
        return selection[0] if selection else None

    def list_selection(self, event):
        self.cancel()
        self.draw_boxes()

    def zoom_by(self, factor):
        self.zoom = min(4.0, max(1.0, self.zoom * factor))
        self.render()

    def render(self, event=None):
        """Scale a display copy and keep the same central location when zooming."""
        canvas = self.canvas
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if min(cw, ch) <= 1:
            return
        center_x, center_y = sum(canvas.xview()) / 2, sum(canvas.yview()) / 2
        scale = self.zoom * min(cw / self.photo.width, ch / self.photo.height)
        w, h = round(self.photo.width * scale), round(self.photo.height * scale)
        self.sx, self.sy = w / self.photo.width, h / self.photo.height
        self.ox, self.oy = max(0, (cw - w) // 2), max(0, (ch - h) // 2)
        self.display = ImageTk.PhotoImage(self.photo.resize((w, h), Image.Resampling.BILINEAR))
        canvas.delete("all")
        canvas.create_image(self.ox, self.oy, anchor="nw", image=self.display)
        canvas.config(scrollregion=(0, 0, max(w, cw), max(h, ch)))
        canvas.xview_moveto(center_x - cw / (2 * max(w, cw)))
        canvas.yview_moveto(center_y - ch / (2 * max(h, ch)))
        self.draw_boxes()

    def draw_boxes(self):
        self.canvas.delete("box")
        if not hasattr(self, "display"):
            return
        for i, word in enumerate(self.store.words[self.page]):
            x, y = self.ox + word.x * self.sx, self.oy + word.y * self.sy
            color = "#ffab32" if i == self.selected() else "#00ecff"
            self.canvas.create_rectangle(x, y, x + word.width * self.sx, y + word.height * self.sy,
                                         outline=color, width=2, tags="box")
            self.canvas.create_text(x - 3, y, text=str(i + 1), anchor="ne", fill=color,
                                    font=("TkDefaultFont", 12, "bold"), tags="box")

    def point(self, event):
        """Undo canvas scrolling, centering and scaling to get photo coordinates."""
        return ((self.canvas.canvasx(event.x) - self.ox) / self.sx,
                (self.canvas.canvasy(event.y) - self.oy) / self.sy)

    def cancel(self):
        self.start = self.replacing = None
        self.canvas.delete("draft")
        self.hint.config(text="Box each underlined word on the primary page. "
                              "Click to select. Right-drag to pan. Esc cancels. Edits autosave.")

    def begin(self, event):
        x, y = self.point(event)
        if 0 <= x <= self.photo.width and 0 <= y <= self.photo.height:
            self.start = x, y

    def drag(self, event):
        if self.start is None:
            return
        x, y = self.start
        self.canvas.delete("draft")
        self.canvas.create_rectangle(
            self.ox + x * self.sx, self.oy + y * self.sy,
            self.canvas.canvasx(event.x), self.canvas.canvasy(event.y),
            outline="#ffab32", width=2, dash=(5, 2), tags="draft",
        )

    def finish(self, event):
        if self.start is None:
            return
        x, y = self.start
        box = photo_box(self.start, self.point(event), self.photo.size)
        self.start = None
        words = self.store.words[self.page].copy()
        if not box or box[2] * self.sx < 3 or box[3] * self.sy < 3:
            self.canvas.delete("draft")
            if self.replacing is None:
                hits = [i for i, w in enumerate(words)
                        if w.x <= x < w.x + w.width and w.y <= y < w.y + w.height]
                self.select(hits[-1] if hits else None)
            return
        if self.replacing is None:
            result = WordDialog(self.root).result
            if not result:
                self.cancel()
                return
            index = len(words)
            words.append(Annotation(*box, *result))
        else:
            index = self.replacing
            old = words[index]
            words[index] = Annotation(*box, old.text, old.phrase_id)
        self.save(words, index)

    def edit(self):
        index = self.selected()
        if index is None:
            return
        words = self.store.words[self.page].copy()
        old = words[index]
        result = WordDialog(self.root, old.text, old.phrase_id).result
        if result and result != (old.text, old.phrase_id):
            words[index] = Annotation(old.x, old.y, old.width, old.height, *result)
            self.save(words, index)

    def redraw(self):
        self.replacing = self.selected()
        if self.replacing is not None:
            self.hint.config(text=f"Drag a new box for word {self.replacing + 1}. Esc cancels.")

    def delete(self):
        index = self.selected()
        if index is not None:
            words = self.store.words[self.page].copy()
            words.pop(index)
            self.save(words)

    def toggle_review(self):
        self.save(self.store.words[self.page], reviewed=not self.store.reviewed[self.page])

    def save(self, words, selected=None, reviewed=False):
        try:
            self.store.update(self.page, words, reviewed)
        except OSError as error:
            messagebox.showerror("Could not save changes", str(error), parent=self.root)
            selected = None
        self.refresh(selected)

    def undo(self):
        try:
            self.store.undo(self.page)
        except OSError as error:
            messagebox.showerror("Could not undo", str(error), parent=self.root)
        self.refresh()


def main():
    root = tk.Tk()
    Annotator(root, GroundTruth(DATA / "annotations"))
    root.mainloop()


if __name__ == "__main__":
    main()

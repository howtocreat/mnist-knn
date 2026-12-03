from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageOps, ImageTk

from predict import predict_digit


SAMPLE = Path(__file__).resolve().parent / "examples" / "digit-7.png"


def open_demo():
    window = tk.Tk()
    window.title("MNIST KNN")
    window.minsize(380, 340)
    panel = ttk.Frame(window, padding=24)
    panel.pack(expand=True, fill="both")
    ttk.Label(panel, text="Handwritten digit recognition", font=("Segoe UI", 16, "bold")).pack(anchor="w")
    ttk.Label(panel, text="Choose an image of one handwritten digit.").pack(anchor="w", pady=(4, 12))
    controls = ttk.Frame(panel)
    controls.pack(anchor="w")
    preview = ttk.Label(panel)
    preview.pack(expand=True, pady=12)
    result = ttk.Label(panel, font=("Segoe UI", 12), wraplength=340)
    result.pack(anchor="w")

    def classify(path):
        result.configure(text="Recognizing digit…")
        window.update_idletasks()
        try:
            digit = predict_digit(path)
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGBA")
                image.thumbnail((156, 156))
                picture = ImageTk.PhotoImage(image)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            preview.configure(image="")
            preview.image = None
            result.configure(text=f"Could not read the digit. {error}")
            return
        preview.configure(image=picture)
        preview.image = picture
        result.configure(text=f"Predicted digit: {digit}")

    def choose_image():
        path = filedialog.askopenfilename(
            parent=window, title="Open a handwritten digit",
            filetypes=[("PNG and JPEG images", "*.png *.jpg *.jpeg"), ("All files", "*")],
        )
        if path:
            classify(Path(path))

    ttk.Button(controls, text="Open an image", command=choose_image).pack(side="left")
    ttk.Button(controls, text="Try sample", command=lambda: classify(SAMPLE)).pack(side="left", padx=(8, 0))
    window.after(10, classify, SAMPLE)
    window.mainloop()


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        raise SystemExit(0 if predict_digit(SAMPLE) == 7 else 1)
    open_demo()

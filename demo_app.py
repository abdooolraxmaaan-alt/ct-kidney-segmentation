"""
demo_app.py - a small desktop app to try the kidney pipeline on CT slices.

It calls the same function other programs use (src.pipeline.segment_kidney_with_details),
so what you see here is exactly what the pipeline produces.

Run from the project folder:
    .venv/bin/python demo_app.py                          (then use the buttons)
    .venv/bin/python demo_app.py sample_test_images       (open a folder straight away)
    .venv/bin/python demo_app.py path/to/slice.npz        (open one slice; a .png works too)
(Windows: .venv\\Scripts\\python demo_app.py)

Opens .npz slices, or the normalised PNGs in sample_test_images/ (the ground truth is then
read from the matching *_mask.png). Shows:
    - the normalised slice, the Phase 1 output (bilateral filter), the predicted mask,
      and the overlay (thin outlines: red = predicted, green = ground truth)
    - Dice and IoU for the slice, and the k-NN's has_kidney and has_tumor predictions
      (with the ground truth when the file has it)
    - the k-NN's test scores (accuracy, sensitivity, specificity, F1, ROC AUC)

Needs Tkinter (part of the standard Python installer on Windows and python.org macOS;
Homebrew Python: brew install python-tk@3.14; Ubuntu: sudo apt install python3-tk).
"""

import argparse
import re
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import matplotlib

matplotlib.use("TkAgg")  # draw matplotlib figures inside the Tkinter window
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import config  # noqa: E402
from src import metrics  # noqa: E402
from src.pipeline import plot_contour_overlay, read_image, segment_kidney_with_details  # noqa: E402

YES_NO = {1: "yes", 0: "no"}


def default_folder() -> Path:
    """Folder the file dialogs start in: the exported test slices, else the prepared slices."""
    for folder in (config.SAMPLE_TEST_IMAGES_DIR, config.SLICES_DIR, config.PROJECT_ROOT):
        if folder.exists():
            return folder
    return Path.cwd()


def slices_in_folder(folder: Path) -> list[Path]:
    """The slices of a folder: its .npz files, or if there are none, its PNGs (not the *_mask.png files)."""
    npz_files = sorted(folder.glob("*.npz"))
    if npz_files:
        return npz_files
    return sorted(path for path in folder.glob("*.png") if not path.stem.endswith("_mask"))


def read_slice_file(path: Path) -> dict:
    """Read one slice (.npz or normalised .png). The ground truth is optional.

    Outputs:
        {"image": 2D array for the pipeline, "ground_truth": bool mask or None,
         "has_tumor": True/False or None (unknown; tumour or cyst, KiTS labels >= 2),
         "case_id", "slice_index" (None if unknown)}
    """
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return {
                "image": data["hu"].astype(np.float32),
                "ground_truth": data["kidney_mask"].astype(bool) if "kidney_mask" in data.files else None,
                # Same rule as the has_tumor label: any tumour (2) or cyst (3) pixel.
                "has_tumor": bool((data["label_map"] >= config.TUMOUR_LABEL).any()) if "label_map" in data.files else None,
                "case_id": int(data["case_id"]) if "case_id" in data.files else None,
                "slice_index": int(data["slice_index"]) if "slice_index" in data.files else None,
            }
    # A PNG: the ground truth, if any, is the matching *_mask.png next to it.
    mask_path = path.with_name(path.stem + "_mask.png")
    numbers = re.match(r"case_(\d+)_slice_(\d+)", path.stem)
    return {
        "image": read_image(path),
        "ground_truth": read_image(mask_path) > 127 if mask_path.exists() else None,
        "has_tumor": None,
        "case_id": int(numbers.group(1)) if numbers else None,
        "slice_index": int(numbers.group(2)) if numbers else None,
    }


def load_classifier_test_scores() -> pd.DataFrame | None:
    """The k-NN test scores per label, from results/tables (None if
    scripts/phase3_train_classifier.py has not been run)."""
    table_path = config.SHARED_CLASSIFICATION_RESULTS_CSV
    if not table_path.exists():
        return None
    table = pd.read_csv(table_path)
    return table[table["evaluation"] == "test"].set_index("target")


class KidneyDemoApp:
    """The main window: buttons on top, four image views on the left, results on the right."""

    def __init__(self, root: tk.Tk):
        """Build the window and remember which slices are open."""
        self.root = root
        self.root.title("Kidney segmentation - demo (KiTS23)")
        self.slice_paths: list[Path] = []
        self.current_index = 0
        self.classifier_scores = load_classifier_test_scores()
        self.build_controls()
        self.build_views()
        self.build_info_panel()
        self.show_message("Open a slice (.npz or .png) or a folder of slices to start.")

    # ---- window layout -------------------------------------------------------
    def build_controls(self) -> None:
        """Top bar: open buttons, previous/next, and the name of the current file."""
        bar = tk.Frame(self.root, padx=8, pady=6)
        bar.pack(side=tk.TOP, fill=tk.X)
        tk.Button(bar, text="Open slice", command=self.open_slice).pack(side=tk.LEFT)
        tk.Button(bar, text="Open folder", command=self.open_folder).pack(side=tk.LEFT, padx=4)
        self.previous_button = tk.Button(bar, text="< Previous", command=self.show_previous, state=tk.DISABLED)
        self.previous_button.pack(side=tk.LEFT, padx=(16, 4))
        self.next_button = tk.Button(bar, text="Next >", command=self.show_next, state=tk.DISABLED)
        self.next_button.pack(side=tk.LEFT)
        self.file_label = tk.Label(bar, text="", anchor="w")
        self.file_label.pack(side=tk.LEFT, padx=16)

    def build_views(self) -> None:
        """Left side: a 2x2 matplotlib figure for the four views."""
        self.figure = Figure(figsize=(9, 8.6), dpi=100)
        self.axes = self.figure.subplots(2, 2)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def build_info_panel(self) -> None:
        """Right side: a read-only text panel for the numbers."""
        self.info_text = tk.Text(self.root, width=44, font=("Courier", 13), padx=10, pady=10, relief=tk.FLAT)
        self.info_text.pack(side=tk.RIGHT, fill=tk.Y)

    def show_message(self, message: str) -> None:
        """Replace the text panel's contents."""
        self.info_text.configure(state=tk.NORMAL)
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert(tk.END, message)
        self.info_text.configure(state=tk.DISABLED)

    # ---- opening files -------------------------------------------------------
    def open_slice(self) -> None:
        """Ask for one .npz or .png file and show it."""
        path = filedialog.askopenfilename(title="Open a slice", initialdir=default_folder(),
                                          filetypes=[("CT slice", "*.npz *.png")])
        if path:
            self.show_files([Path(path)])

    def open_folder(self) -> None:
        """Ask for a folder and show its first slice (Previous/Next move through the rest)."""
        folder = filedialog.askdirectory(title="Open a folder of slices", initialdir=default_folder())
        if folder:
            self.open_path(Path(folder))

    def open_path(self, path: Path) -> None:
        """Open a file or a folder given on the command line or by a dialog."""
        paths = slices_in_folder(path) if path.is_dir() else [path]
        if not paths:
            messagebox.showwarning("No slices", f"No .npz or .png slices found in {path}")
            return
        self.show_files(paths)

    def show_files(self, paths: list[Path], index: int = 0) -> None:
        """Remember the list of slices and show one of them."""
        self.slice_paths = paths
        self.current_index = index
        self.show_current_slice()

    def show_previous(self) -> None:
        """Go one slice back in the open folder."""
        if self.current_index > 0:
            self.current_index -= 1
            self.show_current_slice()

    def show_next(self) -> None:
        """Go one slice forward in the open folder."""
        if self.current_index < len(self.slice_paths) - 1:
            self.current_index += 1
            self.show_current_slice()

    # ---- running the pipeline and showing the result ------------------------
    def show_current_slice(self) -> None:
        """Run the pipeline on the current slice and update every view and number."""
        path = self.slice_paths[self.current_index]
        self.file_label.configure(text=f"{path.name}   ({self.current_index + 1} of {len(self.slice_paths)})")
        self.previous_button.configure(state=tk.NORMAL if self.current_index > 0 else tk.DISABLED)
        self.next_button.configure(
            state=tk.NORMAL if self.current_index < len(self.slice_paths) - 1 else tk.DISABLED)
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            slice_data = read_slice_file(path)
            start = time.perf_counter()
            details = segment_kidney_with_details(slice_data["image"])
            runtime = time.perf_counter() - start
        except Exception as error:  # show the problem instead of closing the app
            messagebox.showerror("Could not process the slice", str(error))
            return
        finally:
            self.root.configure(cursor="")
        self.draw_views(slice_data, details)
        self.show_message(self.results_text(path, slice_data, details, runtime))

    def draw_views(self, slice_data: dict, details: dict) -> None:
        """Normalised slice, Phase 1 output, predicted mask and overlay."""
        for axis in self.axes.ravel():
            axis.clear()
            axis.axis("off")
        self.axes[0, 0].imshow(details["normalised"], cmap="gray", vmin=0, vmax=255)
        self.axes[0, 0].set_title("Slice (contrast stretched to 0-255)", fontsize=10)
        self.axes[0, 1].imshow(details["enhanced"], cmap="gray", vmin=0, vmax=255)
        self.axes[0, 1].set_title("Phase 1 output (bilateral filter)", fontsize=10)
        self.axes[1, 0].imshow(details["mask"], cmap="gray")
        self.axes[1, 0].set_title("Predicted kidney mask (Canny edges)", fontsize=10)
        plot_contour_overlay(self.axes[1, 1], details["normalised"], details["mask"], slice_data["ground_truth"],
                             "Overlay: red = predicted, green = ground truth")
        self.axes[1, 1].title.set_fontsize(10)
        self.figure.tight_layout()
        self.canvas.draw()

    def results_text(self, path: Path, slice_data: dict, details: dict, runtime: float) -> str:
        """The numbers for the right-hand panel."""
        name = (f"Case {slice_data['case_id']}, slice {slice_data['slice_index']}"
                if slice_data["case_id"] is not None else path.name)
        lines = [name, ""]
        truth = slice_data["ground_truth"]
        if truth is not None:
            lines += ["Segmentation (this slice)",
                      f"  Dice   {metrics.dice_coefficient(details['mask'], truth):.3f}",
                      f"  IoU    {metrics.iou_score(details['mask'], truth):.3f}",
                      f"  Area   predicted {int(details['mask'].sum())} px",
                      f"         truth     {int(truth.sum())} px", ""]
        else:
            lines += ["(no ground truth for this file:", " Dice and IoU not available)", ""]

        predictions = details["predictions"]
        kidney_truth = None if truth is None else bool(truth.any())
        truths = {"has_kidney": kidney_truth, "has_tumor": slice_data["has_tumor"]}
        lines.append("Classification (k-NN, this slice)")
        if predictions:
            for label, predicted in predictions.items():
                truth_text = "" if truths[label] is None else f"   (truth: {YES_NO[int(truths[label])]})"
                lines.append(f"  {label:10s} {YES_NO[predicted]:3s}{truth_text}")
        else:
            lines.append("  (models not found: run scripts/phase3_train_classifier.py)")
        lines += ["", "Pipeline: contrast stretching", "  -> bilateral filter -> Canny",
                  "  -> my morphology -> rule filter", "  -> 30 shared features -> k-NN",
                  f"Time:     {runtime:.2f} s", ""]

        if self.classifier_scores is not None:
            k = int(self.classifier_scores["n_neighbors"].iloc[0])
            lines.append(f"k-NN (k = {k}) on the test set")
            lines.append("             acc  sens spec  F1   AUC")
            for label, row in self.classifier_scores.iterrows():
                lines.append(f"  {label:10s} {row['accuracy']:.2f} {row['sensitivity']:.2f} {row['specificity']:.2f} "
                             f"{row['f1']:.2f} {row['roc_auc']:.2f}")
        return "\n".join(lines)


def save_window_screenshot(root: tk.Tk, output_path: Path) -> None:
    """Save a picture of the app window (used to make the README screenshot).

    Uses Pillow's ImageGrab (Pillow comes with matplotlib). On macOS the terminal
    needs Screen Recording permission, otherwise the picture may come out blank.
    """
    from PIL import ImageGrab

    root.update()
    left, top = root.winfo_rootx(), root.winfo_rooty()
    box = (left, top, left + root.winfo_width(), top + root.winfo_height())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ImageGrab.grab(bbox=box).save(output_path)
    print(f"saved {output_path}")


def main() -> None:
    """Start the app; optionally open a slice/folder and save a screenshot, then close."""
    parser = argparse.ArgumentParser(description="Kidney segmentation demo app")
    parser.add_argument("path", nargs="?", help="a .npz or .png slice, or a folder of slices, to open")
    parser.add_argument("--index", type=int, default=0, help="which slice of the folder to show first (0 = first)")
    parser.add_argument("--screenshot", help="save a screenshot of the window to this file, then close")
    arguments = parser.parse_args()

    root = tk.Tk()
    app = KidneyDemoApp(root)
    if arguments.path:
        path = Path(arguments.path)
        paths = slices_in_folder(path) if path.is_dir() else [path]
        app.show_files(paths, min(arguments.index, len(paths) - 1))
    if arguments.screenshot:
        # Wait for the window to be drawn on screen, then capture it and close.
        root.after(2500, lambda: (save_window_screenshot(root, Path(arguments.screenshot)), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()

"""
app.py
------
Tkinter desktop GUI for the Smart File Search system.

Features:
  - Natural language search with Enter key
  - Colour-coded file type badges
  - Match score bar per result (green/amber/red)
  - Double-click to open file via os.startfile() (Windows OS API)
  - Re-index button to rebuild index from scratch
  - Status bar with result count and timing
  - Threaded search so the window never freezes
"""

import os
import threading
import time
import tkinter as tk
from tkinter import messagebox

# Colour palette 
BG      = "#0f1117"
SURFACE = "#1a1d27"
CARD    = "#22263a"
ACCENT  = "#4f8ef7"
TEXT    = "#e8eaf0"
MUTED   = "#6b7280"
SUCCESS = "#34d399"
WARNING = "#fbbf24"
DANGER  = "#f87171"

EXT_COLORS = {
    ".pdf":  "#f87171",
    ".docx": "#60a5fa",
    ".xlsx": "#34d399",
    ".txt":  "#a78bfa",
    ".csv":  "#fbbf24",
    ".md":   "#fb923c",
}


class SmartFileSearchApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Smart File Search — TF-IDF + Cosine Similarity")
        self.geometry("960x640")
        self.configure(bg=BG)
        self.resizable(True, True)
        self._build_ui()
        self._status("Ready — type a query and press Enter or click Search.")

    #  UI Construction

    def _build_ui(self):
        # Header 
        hdr = tk.Frame(self, bg=BG)
        hdr.pack(fill="x", padx=24, pady=(20, 0))

        tk.Label(
            hdr, text="Smart File Search",
            font=("Segoe UI", 22, "bold"), bg=BG, fg=ACCENT
        ).pack(side="left")

        tk.Label(
            hdr, text="TF-IDF · Cosine Similarity · Heap Top-K",
            font=("Segoe UI", 9), bg=BG, fg=MUTED
        ).pack(side="left", padx=(12, 0), pady=(8, 0))

        tk.Button(
            hdr, text="⟳  Re-index Files",
            font=("Segoe UI", 10),
            bg=SURFACE, fg=TEXT,
            activebackground=CARD, activeforeground=ACCENT,
            relief="flat", padx=12, pady=5, cursor="hand2",
            command=self._reindex
        ).pack(side="right")

        # Search bar
        bar = tk.Frame(self, bg=SURFACE, pady=12)
        bar.pack(fill="x", padx=24, pady=16)

        self._query_var = tk.StringVar()
        self._entry = tk.Entry(
            bar, textvariable=self._query_var,
            font=("Segoe UI", 14), bg=CARD, fg=TEXT,
            insertbackground=ACCENT, relief="flat",
            highlightthickness=1, highlightcolor=ACCENT,
            highlightbackground=SURFACE
        )
        self._entry.pack(
            side="left", fill="x", expand=True,
            padx=(14, 8), ipady=8
        )
        self._entry.bind("<Return>", lambda _: self._run_search())
        self._entry.focus()

        tk.Button(
            bar, text="Search",
            font=("Segoe UI", 12, "bold"),
            bg=ACCENT, fg="#ffffff",
            activebackground="#3b6fd4",
            relief="flat", padx=18, pady=8, cursor="hand2",
            command=self._run_search
        ).pack(side="left", padx=(0, 14))

        # Column headers 
        cols_frame = tk.Frame(self, bg=BG)
        cols_frame.pack(fill="x", padx=24)

        headers = [
            ("Type",     7),
            ("File Name", 40),
            ("Size",      9),
            ("Modified",  17),
            ("Match",     14),
        ]
        for label, width in headers:
            tk.Label(
                cols_frame, text=label,
                font=("Segoe UI", 9), bg=BG, fg=MUTED,
                width=width, anchor="w"
            ).pack(side="left")

        tk.Frame(self, bg=MUTED, height=1).pack(fill="x", padx=24, pady=4)

        # Scrollable results area 
        canvas_frame = tk.Frame(self, bg=BG)
        canvas_frame.pack(fill="both", expand=True, padx=24)

        self._canvas = tk.Canvas(canvas_frame, bg=BG, highlightthickness=0)
        scrollbar = tk.Scrollbar(
            canvas_frame, orient="vertical", command=self._canvas.yview
        )
        self._canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)

        self._results_frame = tk.Frame(self._canvas, bg=BG)
        self._canvas_win = self._canvas.create_window(
            (0, 0), window=self._results_frame, anchor="nw"
        )

        self._results_frame.bind(
            "<Configure>",
            lambda e: self._canvas.configure(
                scrollregion=self._canvas.bbox("all")
            )
        )
        self._canvas.bind(
            "<Configure>",
            lambda e: self._canvas.itemconfig(self._canvas_win, width=e.width)
        )
        self._canvas.bind_all(
            "<MouseWheel>",
            lambda e: self._canvas.yview_scroll(
                int(-1 * (e.delta / 120)), "units"
            )
        )

        #  Status bar 
        self._status_var = tk.StringVar()
        tk.Label(
            self, textvariable=self._status_var,
            font=("Segoe UI", 9), bg=SURFACE, fg=MUTED,
            anchor="w", padx=14, pady=5
        ).pack(fill="x", side="bottom")

    #  Search
    def _run_search(self):
        query = self._query_var.get().strip()
        if not query:
            return
        self._status("Searching…")
        self._clear_results()
        threading.Thread(
            target=self._search_thread, args=(query,), daemon=True
        ).start()

    def _search_thread(self, query: str):
        t0 = time.time()
        try:
            from searcher import search
            results = search(query)
        except FileNotFoundError:
            self.after(0, lambda: messagebox.showerror(
                "Index Missing",
                "No index found.\nClick '⟳ Re-index Files' first."
            ))
            self.after(0, lambda: self._status("Error: index not found."))
            return
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Search Error", str(e)))
            self.after(0, lambda: self._status("Search error."))
            return

        elapsed = round(time.time() - t0, 3)
        self.after(0, lambda: self._render_results(results, elapsed))

    #  Render 

    def _clear_results(self):
        for widget in self._results_frame.winfo_children():
            widget.destroy()

    def _render_results(self, results: list, elapsed: float):
        self._clear_results()

        if not results:
            tk.Label(
                self._results_frame,
                text="No matching files found.\n\n"
                     "Tip: Try different keywords. "
                     "Search only matches emphasised text (bold/italic/headings).",
                font=("Segoe UI", 11), bg=BG, fg=MUTED,
                justify="center"
            ).pack(pady=60)
            self._status(f"No results found  ({elapsed}s)")
            return

        for i, result in enumerate(results):
            self._add_result_row(i, result)

        count = len(results)
        self._status(
            f"{count} result{'s' if count != 1 else ''} found in {elapsed}s  "
            f"—  double-click any result to open the file"
        )

    def _add_result_row(self, index: int, result: dict):
        ext       = result.get("extension", "")
        color     = EXT_COLORS.get(ext, MUTED)
        score     = result.get("score", 0)
        score_pct = int(score * 100)
        row_bg    = CARD if index % 2 == 0 else SURFACE

        row = tk.Frame(
            self._results_frame,
            bg=row_bg, pady=9, padx=12, cursor="hand2"
        )
        row.pack(fill="x", pady=1)

        # File type badge
        badge = tk.Label(
            row, text=ext.lstrip(".").upper(),
            font=("Segoe UI", 8, "bold"),
            bg=color, fg="#111111", padx=6, pady=3
        )
        badge.grid(row=0, column=0, padx=(0, 10), sticky="w")

        # File name
        name_lbl = tk.Label(
            row, text=result.get("name", "Unknown"),
            font=("Segoe UI", 11), bg=row_bg, fg=TEXT,
            anchor="w", width=42
        )
        name_lbl.grid(row=0, column=1, sticky="w")

        # Size
        tk.Label(
            row, text=f"{result.get('size_kb', 0)} KB",
            font=("Segoe UI", 9), bg=row_bg, fg=MUTED, width=10
        ).grid(row=0, column=2, sticky="w")

        # Modified date
        tk.Label(
            row, text=result.get("modified", ""),
            font=("Segoe UI", 9), bg=row_bg, fg=MUTED, width=17
        ).grid(row=0, column=3, sticky="w")

        # Score bar
        bar_color = (
            SUCCESS if score_pct >= 60 else
            WARNING if score_pct >= 30 else
            DANGER
        )
        score_frame = tk.Frame(row, bg=row_bg)
        score_frame.grid(row=0, column=4, sticky="w", padx=(8, 0))

        tk.Label(
            score_frame, text=f"{score_pct}%",
            font=("Segoe UI", 9, "bold"),
            bg=row_bg, fg=bar_color, width=5
        ).pack(side="left")

        bar_bg = tk.Frame(score_frame, bg=SURFACE, width=80, height=7)
        bar_bg.pack(side="left", padx=4)
        bar_bg.pack_propagate(False)

        fill_w = max(4, int(80 * score))
        tk.Frame(bar_bg, bg=bar_color, width=fill_w, height=7).place(x=0, y=0)

        # Bind hover highlight and double-click to open
        path = result.get("path", "")
        for widget in [row, badge, name_lbl]:
            widget.bind(
                "<Double-Button-1>",
                lambda e, p=path: self._open_file(p)
            )
            widget.bind(
                "<Enter>",
                lambda e, r=row, orig=row_bg: r.configure(bg=ACCENT + "22")
            )
            widget.bind(
                "<Leave>",
                lambda e, r=row, orig=row_bg: r.configure(bg=orig)
            )

    # File opening 

    def _open_file(self, path: str):
        """Open the file using Windows os.startfile() — default application."""
        if not os.path.exists(path):
            messagebox.showerror(
                "File Not Found",
                f"This file no longer exists:\n{path}"
            )
            return
        try:
            os.startfile(path)
        except Exception as e:
            messagebox.showerror("Could Not Open File", str(e))

    # Re-index

    def _reindex(self):
        from config import ROOT_DIR
        answer = messagebox.askyesno(
            "Re-index Files",
            f"Scan and re-index all supported files in:\n\n{ROOT_DIR}\n\n"
            "This will extract only emphasised text (bold, italic, headings)\n"
            "and rebuild the TF-IDF vocabulary and vector store.\n\n"
            "This may take a few minutes for large folders."
        )
        if not answer:
            return
        self._status("Indexing in progress — please wait…")
        threading.Thread(target=self._reindex_thread, daemon=True).start()

    def _reindex_thread(self):
        try:
            from indexer import build_index
            from config  import ROOT_DIR
            build_index(ROOT_DIR)
            self.after(0, lambda: self._status(
                "Re-indexing complete. You can now search."
            ))
        except Exception as e:
            self.after(0, lambda: messagebox.showerror(
                "Indexing Error", str(e)
            ))

    #  Helpers 

    def _status(self, msg: str):
        self._status_var.set(msg)


# Entry point 

if __name__ == "__main__":
    app = SmartFileSearchApp()
    app.mainloop()

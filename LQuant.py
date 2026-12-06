
from __future__ import annotations 
import os, json, shutil, tempfile, traceback 
from typing import Dict, List, Tuple, Optional 
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from scipy import stats 
from matplotlib.ticker import ScalarFormatter, FuncFormatter 
# Local tools (same folder as this script) 
from analysis_extensions import ( 
    plot_kaplan_meier, 
    run_and_plot_exponential_regression_global, 
    run_and_plot_exponential_regressions_series 
) 
print("=== Plot viewer v2 loaded from:", os.path.abspath(__file__), "===")
# ===== BEGIN Tabbed panel layout + calm light theme =====
import platform
import tkinter as tk
from tkinter import ttk, font as tkfont

# --------------------------------------------------------------------------
# Palette (calm light theme: white panels, soft grey canvas, lavender accent)
# --------------------------------------------------------------------------
C = {
    "chrome":     "#FFFFFF",   # top bar
    "panel":      "#FFFFFF",   # left settings panel
    "panel2":     "#F3F3F8",   # buttons, segmented track, hovered rows
    "panel3":     "#E8E8F3",   # pressed / active
    "field":      "#FFFFFF",   # inputs
    "border":     "#E3E3EC",
    "divider":    "#ECECF2",
    "fg":         "#33354A",
    "muted":      "#8C8EA3",
    "accent":     "#8E8FD6",   # soft lavender
    "accent_hov": "#9FA0DE",
    "accent_act": "#7778C6",
    "accent_fg":  "#FFFFFF",
    "accent_soft":"#EEEEFA",
    "canvas":     "#F6F6F9",   # workspace behind the plot card
    "card":       "#FFFFFF",
}

# LQuant logo (lavender #8E8FD6 badge, white "LQ"), embedded as base64 PNG
LQUANT_LOGO_32 = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAEHElEQVR42sVXS09bVxD+5jzuA2MgiWl4RWkDi8apg7qjVdpNVapWgpINm3RTtlU3Vhb5CVlE7qLqP8jK3URFrbKP6CqiAqQooCpVVAJKAjbgWL6vc6YL4xQVbEyBZDb3XN2jO9+Z+b6ZMwQAxSLL6Wkyt28vDKVSnd9bthPWmhFmqwAQjmdMJBIh5J+CxGy1+urHW7dGVxs+qbG4c+ePKcfr+klJPRDHIYyJcZImpYbWLhITr0XBznc3b354r1hkSQBQKCxNuH7XLyaJkSRhwgxJRHSSAJiZiWCUcpVUGmFtZzKfz81SofConwQWpXQycRwaIpI4RWNmo7UrjYk22OKqYLJ5z0tnoig4decAQEQyigLjeekMk80LgpiK44CFEIQ3ZEIIiuOACWJKAXwpSWI6AbYfCUOSxAD4kgBI4K0ZCXF4uAiH6YHo33171+2Yas1YoFZLQERwHNHUeRRZGMMQgsAMMDO0FlCq/n5kAESAtQzHkfhifACVVzHm5l7gvzxtOH/3YicuZ7vRm3ERx4y/V6tYWtrC9nYExxEtQYhWp1eKcOVKNy6/37XvJ0SEMLQYG8tgevoich/0IEkYvi/x8Ue9+ObGe+jr8xHH3DIdh6bAGEYYmn0nj2OLvj4fn35yHuWtCMXiU5RKIQBgdPQMvvpyEOPj/bh796/WHGuPhLTv9EliMTzcCQB4+HATL18G6OzU8H2JxaUy1tdr6DvvI5NxEce2aRSOJcF0WgMAyuV6ro2xdbAMbG6GYAZSHQrW/s8UNItEQ2ZJwmAG9C7b95LUcUR9j2nNAdFmA0GtliAIDILAoFZLkCSM589rIAKGR9KIIososqhWE/i+wsBgB6LIolQKIWVzOap2nHueQjbbAyEAcJ0DpXKIx493MDbWi6u5M6hWDZaXt+E4AteuvYPOlMKDBy9QqcTwfQVrD0ZAhR8e8UF1wBhGKqUw8+3IgUVofr6EX39bxeBQCp9/1o8LFzpefwtDg/n5EuZ+fwkpW5fEAwHsBdLT7QCEfSFspMPs5rinx8HkxBDOnXNR/Pkplpa2cPas0zL8hwIA6kQ7mJR76z+hUomRy53B15NDCEODZ89qWFwsY3llB64rwU1QHMoBralpkWo8mRnptMbKyjbu3xfIZrvh+xLG8qFNqQ0StidTa+sNaGGxjIXFMpgZUordXsDHrwPtyRVwXVmXSpsHOFEADdke6WoEsH17NyK2AqAnSmkG8CaB2LpPeiIY9p7WHtlmpeo0vFvLWnvEsPcEsSgEQWXDcTzJzObUg85sHMeTQVDZIBYFkc9n19maGak0tHYlwAkflUltjmYAJ1q7UioNtmYmn8+ui2KRZT6fm61VS9dBtOZ5aaWUc+IzglIOeV5agWitVi1dz+dzs6+H07c5nv8DekgQfnPpvXUAAAAASUVORK5CYII="
LQUANT_LOGO_64 = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAIUklEQVR42u1bXWxUxxX+zsydvXt3vV7bUNsxBkypC4TWKklRFCmN4S2FVhFNaylSaZ76WAcFoTwufowQEkof+1QRFMlqwkPatFJRXbehAqI21IRAAGHMT2rz49/9ubtzZ04f7u7aBgPF69TY6yNdybq+dzTnu9855zszO4Q5LJVicfAgmIg4lUqJ+m/s3UmWf8xsf8DMbcy2AU+hEYlRIrpGJP7Ogj4au3O0r6enxzIzHTwI6ukh+8A799/o7e2VXV1dBgCOHPnyDSHlr5jt80q5CEwAawJYa55G/yGEhJAOHOlA6zyIxD+tMb/et2/Tb+/3bU4AUqk+p6dnZ/DOO/9q92KJ30TceGeg88jnswBgiIiK7xCeTmMAzMwMQLpuDI5yUchn+nPZqV++/fZzl0s+PgBA6R+HDn22I+rVfiClasjlpgIiCIAElqSxZYb1vIRjjB71c5OvHTiw7a8zQaBSzPf0kD18eKBTRWIfA4hpnQ+IyMEyMGYOlHIdAFldyO7av7+jv+QzhX+A3333yzaG+IxIJLXOGyKSWEbGzEYpVzLbCYLd1t296VoqVaQ2M6CNOapUNFn88svK+bBCkNQ6HygVTWpjjjLPyAGHj5z/eU2s4Wg6PbpsaP+ocKipaXDS2dG9+/dtfU/09rKExQGtfS5m+WVtRERa+wyLA729LMXQzfOdjqM6iqVOYvmbzOezcBzVMXTzfKeQRHuUigKARfWYVSoKSbRHMOMlYzSIQNXiPRHIGA1mvCQAtBkTAFw9AIBBxgQA0CaIqM5aA1RBApyZCa01IKI6gSq3FQBWAKhyq1j23p86Sxq70jFn5mQuDroQYy84ADrgcBmiOHEpqSKnjWFobWFt6HjpvpQExwnXYngBkagYgFUNLkQxkIKAMTmp8aQFVQhCEFgUCgbxuIPGxhhqaxVcV8AaRjZrMDZewNhYAcZaRF2xYIyYNwDMgOMQfvraOtTWKgDAjZtZvP/+ICIR8T9PTgiC7xskkwqdL69Ce3stkkn1INO0xfBwDmfPjuHCxQk4joAQlYOwqK2vEIScb/CtjQns+mELYrGHT0cpgbVr41i7No729gT++KevYC0qBmHRACAC8nmDtnVx/GTPWggRxr+UhEwmwPXrGUxNaTiOQGNjFK2tMQCAMYzNm5NQSuDD4zcgBC1NBlgLRCICr7zSMsv5gYEx9P9tBJlMUP6yUhI2tNVg1641iMcdGMPYuDGB559rwOkzdxGLObB2fjQQi0X9fN5gy5Yk6uoiZeevXJnCHz6+hUKB4XkOYrHwcl2JS5cn8dHvb8JaLtN++/ZViMVCQJaUEGJmCEH4dnstmMNwsJZx8h934DhhubOWZ12JhMLVq2lcujwJorAUJhIKra0xaG0x31ZOLBb9PU9i1WoXRCEj7t0r4O5dH0qJOenMHD535crUrBLY3BSFtTzvZlYsRvKzlhGNSnjR6RW4sfE8goDxsE2nkDXA+LiepUATtWpp9gJSEoSg8pfUmsvK7xFtPAJty2EDAMoRqGQlY9EAMIaL1C2WI4dCr/jRSznSofAxLqlPW5EOEP//BDhdBfL56Y3aumQEjiTwQxEgWAskatSsHDCVDpZeCAgB5HIGo6OFsjOrV7uor48gCOYOAyFC1qxbF5t1//aID5oRSosOgBD02KvU9V29mi5WhVAHbP/+Kvh5A6LSc9OdoO8bNDREsGVLXZlF2WyAm7eyiCgx7w5xQZWgtYxsNkAQPLoZcl0B15U4/8U4XnhhNaJRCWsZHR31uDeax6lTd2etCRjDqK1V+NHuVnieLAuns/8ew9SUrkgJLigAyWQEnZ1N4ZrAI+Zz/osJZDIB0ukAf+kbxu5da8oA7tzRjA0bErh0abLYCxAaG6P47nfqUVPjIDAMRxJGRnycPn23DN6i9QLMYTZnBuqSCp0vNz32naHrGUxMFOB5EufOjSMed7Cjs6mc3dvWx9G2Pj73hCVhZCSHD4/fgDEMx6HF7QajUTnvjiwURAKnTt3B7REfL764GmvWxMrULzlWks6ZTIBz58Zw+sw9aG0rdr4iAEqK7s8nhqHUkwEwOakh5fTkPc/B4FAaQ9czaGqKoqHBxbbv1aOlJVZ2vq9vGAPnxlEoGCglEImIipqgBWEAM/D55+NPnIFdV8xijbUMNxIWpNu3fQwOppHNBuj62XqUwrulJYYzn94DAPi+KY4jFxcAAKGepyen/lxglhRhXV0EN25kMDycQ3OzB2MYmzbV4o1ffBMXLk6iUDAgAi5cmIQxXJEUrhgAy/wY+frkrAIYxjBOnPgPXn99A6QM2+PmZg/NzR4AoFCwuHhxsnLdgqfQmEN63/oqh999MIQ7d/wHEu3MFaMluyj6uDBxXYmhoQzeOzaIZ57xkExGQACyuQBjY4VZzdSyA6BU/kpL7NevZ2BtutwWS0nz3oRZMgDMTI6RiLhPH/DyDoG5gOCvYXNwZXt8BYAVAKocAGYeF0J+PRnmKa6vQkgw87gAcE1KByBUDwAEltIBgGuCCJ9IqcBcPQAwg6VUIMInwjAf19qvtnwgtPZhmI+L9a1b+4NAD7huDABMFThvXDeGINAD61u39ouuLjIQOKRUlLgKEiEzs1JRgsChri4yIpVi8dabzx5LZ0ZPel7CYeZgGTsfeF7CSWdGT7715rPHUikOf99FBCgp92rtTyjlOsxslqHzRinX0dqfUFLuLbXRoqeHbCoF6u7ePBho/1UA2fB01fJhQvHYnASQDbT/anf35sFUKjxKKwAgBKHP2b+/oz/vT+0motHpcOAlfJKEbYn2RDSa96d2h2cG+5zSOeKVo7P3j1DVh6enmVA9x+f/C3vLfehsPg58AAAAAElFTkSuQmCC"

_DARK_CLASSES = {
    "TFrame", "TLabel", "TLabelframe", "TEntry", "TCombobox", "TCheckbutton",
    "TRadiobutton", "TButton", "TNotebook", "TSpinbox", "TSeparator",
}


def _family() -> str:
    try:
        return tkfont.nametofont("TkDefaultFont").actual("family")
    except Exception:
        return "TkDefaultFont"


def apply_pro_inspector_theme(root: tk.Tk) -> None:
    """Call AFTER your existing light theme. Adds chrome + Dark.* styles."""
    s = ttk.Style(root)
    fam = _family()
    f9, f9b, f8 = (fam, 9), (fam, 9, "bold"), (fam, 8)

    def flat(name, bg, **kw):
        s.configure(name, background=bg, bordercolor=bg, lightcolor=bg,
                    darkcolor=bg, focuscolor=bg, **kw)

    # ---- chrome -----------------------------------------------------------
    s.configure("Chrome.TFrame", background=C["chrome"])
    s.configure("Canvas.TFrame", background=C["canvas"])
    s.configure("Top.TLabel", background=C["chrome"], foreground=C["fg"], font=(fam, 11, "bold"))
    s.configure("TopMuted.TLabel", background=C["chrome"], foreground=C["muted"], font=f9)
    s.configure("FileChip.TLabel", background=C["panel2"], foreground=C["fg"],
                padding=(10, 4), font=f9)
    s.configure("Status.TLabel", background=C["chrome"], foreground=C["muted"], font=f8)
    s.configure("StatusOk.TLabel", background=C["chrome"], foreground=C["accent"], font=f8)

    flat("Top.TButton", C["panel2"], foreground=C["fg"], padding=(12, 5), font=f9)
    s.map("Top.TButton", background=[("pressed", C["panel3"]), ("active", C["panel3"])],
          lightcolor=[("active", C["panel3"])], darkcolor=[("active", C["panel3"])],
          bordercolor=[("active", C["panel3"])])

    flat("Run.TButton", C["accent"], foreground=C["accent_fg"], padding=(16, 5), font=f9b)
    s.map("Run.TButton",
          background=[("pressed", C["accent_act"]), ("active", C["accent_hov"])],
          lightcolor=[("pressed", C["accent_act"]), ("active", C["accent_hov"])],
          darkcolor=[("pressed", C["accent_act"]), ("active", C["accent_hov"])],
          bordercolor=[("pressed", C["accent_act"]), ("active", C["accent_hov"])])

    # ---- icon rail --------------------------------------------------------
    flat("Rail.TButton", C["chrome"], foreground=C["muted"], padding=(2, 8),
         font=f9, anchor="center", justify="center", width=7)
    s.map("Rail.TButton", background=[("active", C["panel2"])],
          foreground=[("active", C["fg"])],
          bordercolor=[("active", C["panel2"])], lightcolor=[("active", C["panel2"])],
          darkcolor=[("active", C["panel2"])])
    flat("RailOn.TButton", C["panel"], foreground=C["accent"], padding=(2, 8),
         font=f9b, anchor="center", justify="center", width=7)
    s.map("RailOn.TButton", background=[("active", C["panel"])])
    s.configure("RailMark.TFrame", background=C["accent"])
    s.configure("RailGap.TFrame", background=C["chrome"])

    # ---- panels -----------------------------------------------------------
    s.configure("Dark.TFrame", background=C["panel"])
    s.configure("Divider.TFrame", background=C["divider"])
    s.configure("Dark.TLabel", background=C["panel"], foreground=C["fg"], font=f9)
    s.configure("DarkMuted.TLabel", background=C["panel"], foreground=C["muted"], font=f8)
    s.configure("PanelTitle.TLabel", background=C["panel"], foreground=C["fg"], font=(fam, 11, "bold"))
    flat("SectionHeader.TButton", C["panel"], foreground=C["muted"], font=f9b,
         anchor="w", padding=(14, 9))
    s.map("SectionHeader.TButton", background=[("active", C["panel2"])],
          foreground=[("active", C["fg"])], bordercolor=[("active", C["panel2"])],
          lightcolor=[("active", C["panel2"])], darkcolor=[("active", C["panel2"])])

    # ---- form controls inside panels ---------------------------------------
    s.configure("Dark.TEntry", fieldbackground=C["field"], foreground=C["fg"],
                insertcolor=C["fg"], bordercolor=C["border"], lightcolor=C["field"],
                darkcolor=C["field"], padding=(6, 4), selectbackground=C["accent"],
                selectforeground=C["accent_fg"])
    s.map("Dark.TEntry", bordercolor=[("focus", C["accent"])],
          lightcolor=[("focus", C["accent"])],
          fieldbackground=[("disabled", C["panel"])], foreground=[("disabled", C["muted"])])

    s.configure("Dark.TCombobox", fieldbackground=C["field"], background=C["panel2"],
                foreground=C["fg"], arrowcolor=C["muted"], bordercolor=C["border"],
                lightcolor=C["field"], darkcolor=C["field"], padding=(6, 4),
                insertcolor=C["fg"], selectbackground=C["field"], selectforeground=C["fg"])
    s.map("Dark.TCombobox",
          fieldbackground=[("readonly", C["field"]), ("disabled", C["panel"])],
          foreground=[("readonly", C["fg"]), ("disabled", C["muted"])],
          selectbackground=[("readonly", C["field"])],
          selectforeground=[("readonly", C["fg"])],
          background=[("active", C["panel3"]), ("readonly", C["panel2"])],
          arrowcolor=[("active", C["accent"])],
          bordercolor=[("focus", C["accent"]), ("active", C["muted"])],
          lightcolor=[("focus", C["accent"])])
    s.configure("Dark.TSpinbox", fieldbackground=C["field"], background=C["panel2"],
                foreground=C["fg"], arrowcolor=C["muted"], bordercolor=C["border"],
                lightcolor=C["field"], darkcolor=C["field"], padding=(6, 4))

    for w in ("Dark.TCheckbutton", "Dark.TRadiobutton"):
        s.configure(w, background=C["panel"], foreground=C["fg"], font=f9,
                    indicatorbackground=C["field"], indicatorforeground=C["accent_fg"],
                    upperbordercolor=C["border"], lowerbordercolor=C["border"],
                    focuscolor=C["panel"])
        s.map(w, background=[("active", C["panel"])],
              indicatorbackground=[("selected", C["accent"]), ("active", C["panel2"])],
              foreground=[("disabled", C["muted"])])

    s.configure("Dark.TButton", background=C["panel2"], foreground=C["fg"],
                bordercolor=C["border"], lightcolor=C["panel2"], darkcolor=C["panel2"],
                focuscolor=C["panel2"], padding=(10, 4), font=f9)
    s.map("Dark.TButton", background=[("pressed", C["panel3"]), ("active", C["panel3"])],
          lightcolor=[("active", C["panel3"])], darkcolor=[("active", C["panel3"])],
          bordercolor=[("active", C["muted"])], foreground=[("disabled", C["muted"])])

    s.configure("Dark.TLabelframe", background=C["panel"], bordercolor=C["divider"],
                lightcolor=C["panel"], darkcolor=C["panel"], padding=(10, 6))
    s.configure("Dark.TLabelframe.Label", background=C["panel"], foreground=C["muted"], font=f8)
    s.configure("Dark.TSeparator", background=C["divider"])

    s.configure("Dark.TNotebook", background=C["panel"], borderwidth=0,
                bordercolor=C["panel"], lightcolor=C["panel"], darkcolor=C["panel"],
                tabmargins=(0, 0, 0, 0))
    s.configure("Dark.TNotebook.Tab", background=C["panel"], foreground=C["muted"],
                padding=(9, 4), bordercolor=C["panel"], lightcolor=C["panel"],
                darkcolor=C["panel"], font=f8)
    s.map("Dark.TNotebook.Tab",
          background=[("selected", C["panel2"]), ("active", C["panel2"])],
          foreground=[("selected", C["accent"]), ("active", C["fg"])],
          lightcolor=[("selected", C["panel2"])], bordercolor=[("selected", C["panel2"])])

    s.configure("Dark.Vertical.TScrollbar", troughcolor=C["panel"], background=C["panel2"],
                bordercolor=C["panel"], lightcolor=C["panel2"], darkcolor=C["panel2"],
                arrowcolor=C["muted"], gripcount=0, arrowsize=11)
    s.map("Dark.Vertical.TScrollbar", background=[("active", C["panel3"])])
    s.configure("Dark.TPanedwindow", background=C["divider"])

    # ---- calm tabbed layout extras ------------------------------------------
    s.configure("Badge.TLabel", background=C["accent"], foreground=C["accent_fg"],
                font=(fam, 9, "bold"), padding=(6, 3))
    s.configure("Brand.TLabel", background=C["chrome"], foreground=C["fg"],
                font=(fam, 13, "bold"))
    s.configure("FileName.TLabel", background=C["chrome"], foreground=C["fg"], font=(fam, 10))
    flat("Top.TButton", C["chrome"], foreground=C["fg"], padding=(12, 5), font=f9)
    s.configure("Top.TButton", bordercolor=C["border"])
    s.map("Top.TButton", background=[("pressed", C["panel3"]), ("active", C["panel2"])],
          bordercolor=[("active", C["border"]), ("!active", C["border"])],
          lightcolor=[("active", C["panel2"])], darkcolor=[("active", C["panel2"])])
    # project switcher tabs in the top bar
    flat("ProjTab.TButton", C["chrome"], foreground=C["muted"], padding=(10, 5), font=f9)
    s.map("ProjTab.TButton", background=[("active", C["panel2"])], foreground=[("active", C["fg"])],
          bordercolor=[("active", C["panel2"])], lightcolor=[("active", C["panel2"])],
          darkcolor=[("active", C["panel2"])])
    flat("ProjTabOn.TButton", C["accent_soft"], foreground=C["accent_act"], padding=(10, 5), font=f9b)
    s.map("ProjTabOn.TButton", background=[("active", C["accent_soft"])])
    flat("ProjClose.TButton", C["chrome"], foreground=C["muted"], padding=(4, 5), font=f9, width=2)
    s.map("ProjClose.TButton", background=[("active", C["panel3"])], foreground=[("active", C["fg"])],
          bordercolor=[("active", C["panel3"])], lightcolor=[("active", C["panel3"])],
          darkcolor=[("active", C["panel3"])])
    flat("ProjCloseOn.TButton", C["accent_soft"], foreground=C["accent_act"], padding=(4, 5), font=f9, width=2)
    s.map("ProjCloseOn.TButton", background=[("active", C["panel3"])])
    # figure tabs (Figure 1, 2, 3...) above the plot, inside a project
    flat("FigTab.TButton", C["canvas"], foreground=C["muted"], padding=(10, 4), font=f9)
    s.map("FigTab.TButton", background=[("active", C["panel2"])], foreground=[("active", C["fg"])],
          bordercolor=[("active", C["panel2"])], lightcolor=[("active", C["panel2"])],
          darkcolor=[("active", C["panel2"])])
    flat("FigTabOn.TButton", "#FFFFFF", foreground=C["fg"], padding=(10, 4), font=f9b)
    s.map("FigTabOn.TButton", background=[("active", "#FFFFFF")])
    flat("FigClose.TButton", C["canvas"], foreground=C["muted"], padding=(3, 4), font=f9, width=2)
    s.map("FigClose.TButton", background=[("active", C["panel3"])], foreground=[("active", C["fg"])],
          bordercolor=[("active", C["panel3"])], lightcolor=[("active", C["panel3"])],
          darkcolor=[("active", C["panel3"])])
    flat("FigCloseOn.TButton", "#FFFFFF", foreground=C["muted"], padding=(3, 4), font=f9, width=2)
    s.map("FigCloseOn.TButton", background=[("active", C["panel3"])])
    s.configure("Seg.TFrame", background=C["panel2"])
    flat("Seg.TButton", C["panel2"], foreground=C["muted"], padding=(4, 6), font=f9, anchor="center")
    s.map("Seg.TButton", background=[("active", C["panel3"])], foreground=[("active", C["fg"])],
          bordercolor=[("active", C["panel3"])], lightcolor=[("active", C["panel3"])],
          darkcolor=[("active", C["panel3"])])
    flat("SegOn.TButton", C["card"], foreground=C["fg"], padding=(4, 6), font=f9b, anchor="center")
    s.map("SegOn.TButton", background=[("active", C["card"])])
    flat("RunBig.TButton", C["accent"], foreground=C["accent_fg"], padding=(16, 10), font=(fam, 10, "bold"))
    s.map("RunBig.TButton",
          background=[("pressed", C["accent_act"]), ("active", C["accent_hov"])],
          lightcolor=[("pressed", C["accent_act"]), ("active", C["accent_hov"])],
          darkcolor=[("pressed", C["accent_act"]), ("active", C["accent_hov"])],
          bordercolor=[("pressed", C["accent_act"]), ("active", C["accent_hov"])])
    s.configure("Card.TFrame", background=C["card"], bordercolor=C["border"], relief="solid", borderwidth=1)
    s.configure("CardFlat.TFrame", background=C["card"])
    s.configure("Summary.TLabel", background=C["card"], foreground=C["fg"], font=f9)
    s.configure("SummaryDot.TLabel", background=C["card"], foreground=C["border"], font=f9)
    s.configure("SummaryDotOk.TLabel", background=C["card"], foreground=C["accent"], font=f9)
    s.configure("Status.TLabel", background=C["card"], foreground=C["muted"], font=f8)
    s.configure("StatusOk.TLabel", background=C["card"], foreground=C["accent"], font=f8)
    s.configure("Center.TNotebook", background=C["canvas"], borderwidth=0, bordercolor=C["canvas"],
                lightcolor=C["canvas"], darkcolor=C["canvas"], tabmargins=(0, 0, 0, 8))
    s.configure("Center.TNotebook.Tab", background=C["canvas"], foreground=C["muted"],
                padding=(12, 6), bordercolor=C["canvas"], lightcolor=C["canvas"],
                darkcolor=C["canvas"], font=f9, borderwidth=0)
    s.map("Center.TNotebook.Tab",
          background=[("selected", C["canvas"]), ("active", C["canvas"])],
          foreground=[("selected", C["accent_act"]), ("active", C["fg"])],
          font=[("selected", f9b)],
          bordercolor=[("selected", C["canvas"])], lightcolor=[("selected", C["canvas"])])
    s.configure("PanelFoot.TFrame", background=C["panel"])
    s.configure("Toggle.TCheckbutton", background=C["panel"], foreground=C["muted"], font=f8,
                indicatorbackground=C["field"], indicatorforeground=C["accent_fg"],
                upperbordercolor=C["border"], lowerbordercolor=C["border"], focuscolor=C["panel"])
    s.map("Toggle.TCheckbutton", background=[("active", C["panel"])],
          indicatorbackground=[("selected", C["accent"]), ("active", C["panel2"])])


class DarkScope:
    """Re-styles every default-styled widget created inside the given
    containers as Dark.*, including rows your code rebuilds later
    (group colour rows etc.). Widgets with an explicit style are left alone."""

    def __init__(self, root: tk.Misc, *containers: tk.Misc):
        self._paths = [str(c) for c in containers]
        root.bind_all("<Map>", self._on_map, add="+")

    def _inside(self, w) -> bool:
        p = str(w)
        return any(p == c or p.startswith(c + ".") for c in self._paths)

    def _on_map(self, event):
        w = event.widget
        if isinstance(w, str):
            return
        self.restyle(w)

    def restyle(self, w) -> None:
        if not self._inside(w):
            return
        try:
            if isinstance(w, ttk.Widget):
                cls = w.winfo_class()
                if cls == "TScrollbar":
                    if not w.cget("style") and str(w.cget("orient")) == "vertical":
                        w.configure(style="Dark.Vertical.TScrollbar")
                elif cls in _DARK_CLASSES and not w.cget("style"):
                    w.configure(style="Dark." + cls)
                    if cls == "TLabel" and str(w.cget("foreground")):
                        w.configure(foreground=C["muted"])
            elif isinstance(w, (tk.Listbox, tk.Text)):
                w.configure(bg=C["field"], fg=C["fg"], selectbackground=C["accent"],
                            selectforeground=C["accent_fg"], relief="flat", borderwidth=0,
                            highlightthickness=1, highlightbackground=C["border"],
                            highlightcolor=C["accent"])
                if isinstance(w, tk.Listbox):
                    w.configure(activestyle="none")
                else:
                    w.configure(insertbackground=C["fg"])
        except tk.TclError:
            pass

    def restyle_tree(self, w) -> None:
        self.restyle(w)
        for child in w.winfo_children():
            self.restyle_tree(child)


class ScrollFrame(ttk.Frame):
    """Vertically scrollable dark frame. Put widgets in `.inner`."""

    def __init__(self, master, **kw):
        super().__init__(master, style="Dark.TFrame", **kw)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, background=C["panel"])
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview,
                                  style="Dark.Vertical.TScrollbar")
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vbar.pack(side="right", fill="y")
        self.inner = ttk.Frame(self.canvas, style="Dark.TFrame")
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda _e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _scroll(self, units):
        top, bottom = self.canvas.yview()
        if top <= 0 and bottom >= 1:
            return  # content fits, don't scroll
        self.canvas.yview_scroll(units, "units")

    def _bind_wheel(self, _e=None):
        sysname = platform.system()
        if sysname == "Windows":
            self.canvas.bind_all("<MouseWheel>", lambda e: self._scroll(-int(e.delta / 120) * 3))
        elif sysname == "Darwin":
            self.canvas.bind_all("<MouseWheel>", lambda e: self._scroll(-int(e.delta)))
        else:
            self.canvas.bind_all("<Button-4>", lambda e: self._scroll(-3))
            self.canvas.bind_all("<Button-5>", lambda e: self._scroll(3))

    def _unbind_wheel(self, _e=None):
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.unbind_all(seq)


class Section(ttk.Frame):
    """Collapsible inspector section. Grid your label/field rows into `.body`."""

    def __init__(self, master, title: str, open_: bool = True):
        super().__init__(master, style="Dark.TFrame")
        self._title = title.upper()
        self._open = open_
        self.header = ttk.Button(self, style="SectionHeader.TButton", command=self.toggle)
        self.header.pack(fill="x")
        self.body = ttk.Frame(self, style="Dark.TFrame", padding=(14, 0, 14, 12))
        self.body.grid_columnconfigure(0, minsize=118)
        self.body.grid_columnconfigure(1, weight=1)
        ttk.Frame(self, style="Divider.TFrame", height=1).pack(side="bottom", fill="x")
        self._sync()

    def _sync(self):
        self.header.configure(text=("▾   " if self._open else "▸   ") + self._title)
        if self._open:
            self.body.pack(fill="x", before=self.pack_slaves()[-1] if self.pack_slaves() else None)
        else:
            self.body.pack_forget()

    def toggle(self):
        self._open = not self._open
        self._sync()


class Inspector(ttk.Frame):
    """Right-hand settings panel with one scrollable page per rail button."""

    def __init__(self, master, scope: DarkScope | None = None, **kw):
        super().__init__(master, style="Dark.TFrame", **kw)
        self.scope = scope
        head = ttk.Frame(self, style="Dark.TFrame", padding=(14, 12, 14, 8))
        head.pack(fill="x")
        self.title = ttk.Label(head, text="", style="PanelTitle.TLabel")
        self.title.pack(side="left")
        self.subtitle = ttk.Label(head, text="", style="DarkMuted.TLabel")
        self.subtitle.pack(side="left", padx=(8, 0), pady=(3, 0))
        ttk.Frame(self, style="Divider.TFrame", height=1).pack(fill="x")
        self._pages: dict[str, tuple[ScrollFrame, str, str]] = {}
        self.current = None

    def add_page(self, key: str, title: str, subtitle: str = "") -> ScrollFrame:
        sf = ScrollFrame(self)
        self._pages[key] = (sf, title, subtitle)
        if self.current is None:
            self.show(key)
        return sf

    def page(self, key: str) -> ttk.Frame:
        return self._pages[key][0].inner

    def show(self, key: str) -> None:
        if self.current == key:
            return
        if self.current is not None:
            self._pages[self.current][0].pack_forget()
        sf, title, subtitle = self._pages[key]
        sf.pack(fill="both", expand=True)
        self.title.configure(text=title)
        self.subtitle.configure(text=subtitle)
        self.current = key
        if self.scope is not None:
            self.scope.restyle_tree(sf)


class TabbedPanel(ttk.Frame):
    """Left settings panel: a segmented tab switcher on top, one scrollable
    page per tab, and a footer (Run analysis + auto-update) pinned below."""

    def __init__(self, master, scope: DarkScope | None = None, **kw):
        super().__init__(master, style="Dark.TFrame", **kw)
        self.scope = scope
        head = ttk.Frame(self, style="Dark.TFrame", padding=(14, 14, 14, 10))
        head.pack(side="top", fill="x")
        self._seg = ttk.Frame(head, style="Seg.TFrame", padding=3)
        self._seg.pack(fill="x")
        self.footer = ttk.Frame(self, style="PanelFoot.TFrame", padding=(14, 12, 14, 12))
        self.footer.pack(side="bottom", fill="x")
        ttk.Frame(self, style="Divider.TFrame", height=1).pack(side="bottom", fill="x")
        self._body = ttk.Frame(self, style="Dark.TFrame")
        self._body.pack(side="top", fill="both", expand=True)
        self._pages: dict = {}
        self._btns: dict = {}
        self._alias: dict = {}
        self.current = None

    def add_page(self, key: str, label: str) -> ScrollFrame:
        sf = ScrollFrame(self._body)
        self._pages[key] = sf
        col = len(self._btns)
        b = ttk.Button(self._seg, text=label, style="Seg.TButton", takefocus=False,
                       command=lambda k=key: self.show(k))
        b.grid(row=0, column=col, sticky="we", padx=1)
        self._seg.grid_columnconfigure(col, weight=1, uniform="seg")
        self._btns[key] = b
        if self.current is None:
            self.show(key)
        return sf

    def alias(self, name: str, key: str) -> None:
        self._alias[name] = key

    def page(self, key: str) -> ttk.Frame:
        return self._pages[self._alias.get(key, key)].inner

    def show(self, key: str) -> None:
        key = self._alias.get(key, key)
        if self.current == key:
            return
        if self.current is not None:
            self._pages[self.current].pack_forget()
        self._pages[key].pack(fill="both", expand=True)
        for k, b in self._btns.items():
            b.configure(style="SegOn.TButton" if k == key else "Seg.TButton")
        self.current = key
        if self.scope is not None:
            self.scope.restyle_tree(self._pages[key])


class IconRail(ttk.Frame):
    """Narrow vertical nav. Buttons in the same group behave like tabs."""

    def __init__(self, master):
        super().__init__(master, style="Chrome.TFrame", padding=(0, 6))
        self._btns: dict[str, tuple[ttk.Button, ttk.Frame, str]] = {}
        self._bottom = ttk.Frame(self, style="Chrome.TFrame")
        self._bottom.pack(side="bottom", fill="x")

    def add(self, key, glyph, label, command, group=None, bottom=False) -> ttk.Button:
        parent = self._bottom if bottom else self
        row = ttk.Frame(parent, style="Chrome.TFrame")
        row.pack(side="top", fill="x", pady=1)
        mark = ttk.Frame(row, style="RailGap.TFrame", width=3)
        mark.pack(side="left", fill="y")
        btn = ttk.Button(row, text=f"{glyph}\n{label}", style="Rail.TButton", takefocus=False)
        btn.pack(side="left", fill="x", expand=True)

        def _cmd():
            if group:
                self.select(key)
            command()
        btn.configure(command=_cmd)
        self._btns[key] = (btn, mark, group)
        return btn

    def separator(self):
        ttk.Frame(self, style="Divider.TFrame", height=1).pack(fill="x", padx=12, pady=6)

    def select(self, key):
        if key not in self._btns:
            return
        group = self._btns[key][2]
        for k, (b, m, g) in self._btns.items():
            if g == group:
                on = (k == key)
                b.configure(style="RailOn.TButton" if on else "Rail.TButton")
                m.configure(style="RailMark.TFrame" if on else "RailGap.TFrame")


def stack_pairs(frame: tk.Misc, label_min: int = 118) -> None:
    """Turn a wide 'label | field | label | field ...' grid into a single
    'label | field' column so it fits a narrow inspector. Order is kept:
    row 0 pair 1, row 0 pair 2, row 1 pair 1, ..."""
    items = [(w, w.grid_info()) for w in frame.grid_slaves()]
    items = [(w, i) for w, i in items if i]
    if not items:
        return
    maxcol = max(int(i["column"]) + int(i["columnspan"]) - 1 for _, i in items)
    npairs = maxcol // 2 + 1
    for w, i in items:
        r, c, span = int(i["row"]), int(i["column"]), int(i["columnspan"])
        new_col = c % 2
        new_span = 2 if (span >= 2 and new_col == 0) else 1
        w.grid_configure(row=r * npairs + c // 2, column=new_col, columnspan=new_span,
                         padx=(0 if new_col == 0 else (8, 0)))
    for col in range(max(maxcol + 1, 2)):
        frame.grid_columnconfigure(col, weight=0, minsize=0, uniform="")
    frame.grid_columnconfigure(0, minsize=label_min)
    frame.grid_columnconfigure(1, weight=1)


def _rows_for_label(frame: tk.Misc, text: str):
    for w in frame.grid_slaves():
        try:
            if w.winfo_class() == "TLabel" and str(w.cget("text")) == text:
                row = int(w.grid_info()["row"])
                return [x for x in frame.grid_slaves() if x.grid_info()
                        and int(x.grid_info()["row"]) == row]
        except (tk.TclError, KeyError):
            continue
    return []


def show_when(var: tk.Variable, predicate, frame: tk.Misc, *labels: str) -> None:
    """Hide the rows labelled `labels` in `frame` unless predicate(var.get())."""
    rows = []
    for t in labels:
        rows.extend(_rows_for_label(frame, t))

    def _apply(*_):
        on = bool(predicate(var.get()))
        for w in rows:
            (w.grid if on else w.grid_remove)()
    var.trace_add("write", _apply)
    _apply()
# ===== END Tabbed panel layout + calm light theme =====


# Local import path insurance 
import sys 
_THIS_DIR = os.path.dirname(os.path.abspath(__file__)) 
if _THIS_DIR not in sys.path: 
    sys.path.insert(0, _THIS_DIR) 
# ===== BEGIN inlined significance_selector.py =====
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def _s(x) -> str:
    """Coerce anything to a stable string label."""
    return "" if x is None else str(x)


def norm_token(a, b) -> str:
    """Order-independent pair token. Always operates on string form."""
    a, b = _s(a), _s(b)
    return f"{a}\n{b}" if a <= b else f"{b}\n{a}"


def build_pair_tokens(cats: Sequence) -> List[str]:
    """All unordered category pairs as normalised tokens."""
    labels = sorted({_s(c) for c in cats})
    out = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            out.append(norm_token(labels[i], labels[j]))
    return out


def token_to_display(tok: str) -> str:
    if "\n" not in tok:
        return tok
    a, b = tok.split("\n", 1)
    return f"{a} \u2194 {b}"


def display_to_token(disp: str) -> str:
    if " \u2194 " in disp:
        a, b = disp.split(" \u2194 ", 1)
        return norm_token(a, b)
    return disp


# ---------------------------------------------------------------------------
# Marker formatting (kept local so the module is self-contained)
# ---------------------------------------------------------------------------

def format_sig_marker(p: Optional[float], mode: str = "stars") -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    p = float(p)
    m = (mode or "stars").lower()
    if m == "pvalue":
        if p < 1e-4:
            return f"p = {p:.1e}"
        return f"p = {p:.4f}"
    if m == "ns_stars":
        if p > 0.05: return "ns"
    # default: stars
    if p <= 1e-4: return "****"
    if p <= 1e-3: return "***"
    if p <= 1e-2: return "**"
    if p <= 5e-2: return "*"
    return "ns"


# ---------------------------------------------------------------------------
# Tiered bracket stacking (unchanged algorithm, no silent cap)
# ---------------------------------------------------------------------------

def _bracket_x_overlaps(b1, b2, eps=1e-9) -> bool:
    return not (b1["x2"] < b2["x1"] - eps or b2["x2"] < b1["x1"] - eps)


def _tiered_stack_brackets(comparisons: List[dict], stack_step: float,
                           collision_k: float) -> List[dict]:
    """Sort shortest -> longest, place each strictly above every already-placed
    bracket whose x-range it overlaps. No brackets are dropped."""
    comps = sorted(comparisons, key=lambda c: (c["x2"] - c["x1"], c["x1"]))
    placed: List[dict] = []
    for c in comps:
        y = c["base_y"]
        overlaps = [b["y"] for b in placed if _bracket_x_overlaps(c, b)]
        if overlaps:
            y = max(y, max(overlaps) + stack_step * max(1.0, collision_k))
        placed.append({**c, "y": y})
    return placed


# ---------------------------------------------------------------------------
# Bracket computation (fixed)
# ---------------------------------------------------------------------------

def _padj(res: dict) -> Optional[float]:
    p = res.get("p_adj")
    if p is None:
        p = res.get("p_raw")
    try:
        p = float(p)
        return p if np.isfinite(p) else None
    except (TypeError, ValueError):
        return None


def _welch_pvalue(va, vb) -> Optional[float]:
    try:
        va = np.asarray(va, dtype=float); vb = np.asarray(vb, dtype=float)
        va = va[~np.isnan(va)]; vb = vb[~np.isnan(vb)]
        if len(va) < 2 or len(vb) < 2:
            return None
        return float(stats.ttest_ind(va, vb, equal_var=False).pvalue)
    except Exception:
        return None


def compute_brackets_from_selection(
    categories: Sequence,
    pairwise_results: Sequence[dict],
    alpha: float,
    x: Sequence[float],
    bar_tops: Sequence[float],
    base_gap: float,
    stack_step: float,
    line_h: float,
    selected_tokens: Iterable[str],
    require_sig: bool = False,
    sig_marker_mode: str = "stars",
    collision_k: float = 1.0,
    top_margin_factor: float = 0.05,
    data_dict: Optional[Dict] = None,
) -> Tuple[List[dict], float, List[dict]]:
    """
    Returns (bracket_layout, required_ymax, skipped_report).

    `skipped_report` is a list of {token, reason} dicts so callers can tell
    the user WHY a selected pair was not drawn.
    """
    cats_str = [_s(c) for c in categories]
    idx = {c: i for i, c in enumerate(cats_str)}

    # data_dict may be keyed by the original label types (int, np.str_, ...).
    # Build a string-keyed mirror so the Welch fallback finds the samples
    # regardless of the caller's key type.
    data_by_str: Dict[str, object] = {}
    if data_dict is not None:
        for k, v in data_dict.items():
            data_by_str[_s(k)] = v

    # Build lookup with string-normalised tokens so mixed/numeric labels
    # match cleanly.
    lookup: Dict[str, dict] = {}
    for res in (pairwise_results or []):
        g1 = res.get("ref"); g2 = res.get("group")
        if g1 is None or g2 is None:
            continue
        lookup[norm_token(g1, g2)] = res

    candidates: List[dict] = []
    skipped: List[dict] = []
    seen = set()

    bar_tops = np.asarray(bar_tops, dtype=float) if len(bar_tops) else np.array([0.0])

    for tok in (selected_tokens or []):
        if "\n" not in tok:
            skipped.append({"token": tok, "reason": "malformed token"}); continue
        a, b = tok.split("\n", 1)
        a, b = _s(a), _s(b)
        key = norm_token(a, b)
        if key in seen:
            continue
        seen.add(key)
        if a not in idx or b not in idx:
            skipped.append({"token": key, "reason": "group not in current plot"})
            continue

        res = lookup.get(key)
        p_adj = _padj(res) if res else None

        # Welch fallback for missing pairs OR unusable p-values.
        if (res is None or p_adj is None) and a in data_by_str and b in data_by_str:
            p_fallback = _welch_pvalue(data_by_str[a], data_by_str[b])
            if p_fallback is not None:
                res = {"ref": a, "group": b, "p_raw": p_fallback, "p_adj": p_fallback,
                       "_fallback": "welch"}
                p_adj = p_fallback

        if res is None or p_adj is None:
            skipped.append({"token": key, "reason": "no p-value available"})
            continue

        if require_sig and p_adj > float(alpha):
            skipped.append({"token": key, "reason": f"p={p_adj:.4g} > alpha"})
            continue

        i1, i2 = idx[a], idx[b]
        lo, hi = sorted([i1, i2])
        base_y = float(np.nanmax(bar_tops[lo:hi + 1])) + base_gap
        candidates.append({
            "x1": float(x[i1]), "x2": float(x[i2]),
            "base_y": base_y,
            "text": format_sig_marker(p_adj, sig_marker_mode),
            "p_adj": p_adj,
            "pair": (a, b),
            "fallback": res.get("_fallback"),
        })

    brackets = _tiered_stack_brackets(candidates, stack_step, collision_k)
    if brackets:
        highest = max(b["y"] for b in brackets) + line_h
    else:
        highest = float(np.nanmax(bar_tops)) if len(bar_tops) else 1.0
    required_ymax = highest * (1.0 + top_margin_factor)
    return brackets, required_ymax, skipped


def compute_brackets_default_only(
    categories: Sequence,
    pairwise_results: Sequence[dict],
    alpha: float,
    x: Sequence[float],
    bar_tops: Sequence[float],
    base_gap: float,
    stack_step: float,
    line_h: float,
    default_ref,
    sig_marker_mode: str = "stars",
    collision_k: float = 1.0,
    top_margin_factor: float = 0.05,
    data_dict: Optional[Dict] = None,
) -> Tuple[List[dict], float, List[dict]]:
    """Convenience: brackets for every pair involving `default_ref`."""
    ref = _s(default_ref)
    tokens = [norm_token(ref, _s(c)) for c in categories if _s(c) != ref]
    return compute_brackets_from_selection(
        categories, pairwise_results, alpha, x, bar_tops,
        base_gap, stack_step, line_h, tokens,
        require_sig=True,
        sig_marker_mode=sig_marker_mode,
        collision_k=collision_k,
        top_margin_factor=top_margin_factor,
        data_dict=data_dict,
    )


# ---------------------------------------------------------------------------
# Rebuilt Custom-selector UI panel
# ---------------------------------------------------------------------------

class SignificanceSelectorPanel(ttk.LabelFrame):
    """
    Self-contained Tk panel for choosing pairwise comparisons.

    Usage:
        panel = SignificanceSelectorPanel(
            parent,
            get_categories=lambda: list(data_dict.keys()),
            get_pairwise_results=lambda: last_results.get("pairwise_results", []),
            get_alpha=lambda: float(alpha.get()),
        )
        panel.grid(...)

        # Later, when plotting:
        tokens   = panel.get_selected_tokens()
        only_sig = panel.only_significant.get()

    The panel exposes:
        .only_significant  BooleanVar  ("Only draw significant" filter)
        .selected_var      StringVar   (comma-joined tokens, for cfg round-trip)
    """

    def __init__(self, master,
                 get_categories: Callable[[], Sequence],
                 get_pairwise_results: Callable[[], Sequence[dict]] = lambda: [],
                 get_alpha: Callable[[], float] = lambda: 0.05,
                 **kwargs):
        super().__init__(master, text="Custom comparison selector",
                         padding=(6, 4), **kwargs)
        self._get_cats = get_categories
        self._get_pairs = get_pairwise_results
        self._get_alpha = get_alpha

        self.only_significant = tk.BooleanVar(value=False)
        self.selected_var = tk.StringVar(value="")

        self._tokens: List[str] = []             # available tokens
        self._selected: List[str] = []           # chosen tokens (order preserved)

        self._build_ui()
        self.refresh_pairs()

    # -- UI --------------------------------------------------------------
    def _build_ui(self):
        self.columnconfigure(1, weight=1)
        self.columnconfigure(3, weight=1)
        self.rowconfigure(2, weight=1)

        ttk.Label(self, text="Available pairs:").grid(row=0, column=0,
                                                      columnspan=2, sticky="w")
        ttk.Label(self, text="Selected:").grid(row=0, column=2,
                                               columnspan=2, sticky="w", padx=(8, 0))

        avail_frame = ttk.Frame(self)
        avail_frame.grid(row=1, column=0, columnspan=2, sticky="nsew",
                         rowspan=2, padx=(0, 4))
        avail_frame.columnconfigure(0, weight=1)
        avail_frame.rowconfigure(1, weight=1)

        self._filter_var = tk.StringVar()
        self._filter_var.trace_add("write", lambda *_: self._apply_filter())
        ttk.Entry(avail_frame, textvariable=self._filter_var
                  ).grid(row=0, column=0, sticky="ew", pady=(0, 2))

        self.avail_list = tk.Listbox(avail_frame, selectmode="extended",
                                     exportselection=False, height=10)
        self.avail_list.grid(row=1, column=0, sticky="nsew")
        avail_sb = ttk.Scrollbar(avail_frame, orient="vertical",
                                 command=self.avail_list.yview)
        avail_sb.grid(row=1, column=1, sticky="ns")
        self.avail_list.configure(yscrollcommand=avail_sb.set)

        btn_col = ttk.Frame(self)
        btn_col.grid(row=1, column=2, rowspan=2, sticky="ns", padx=4)
        ttk.Button(btn_col, text="Add \u25b6",  width=10,
                   command=self._on_add).pack(pady=2)
        ttk.Button(btn_col, text="\u25c0 Remove", width=10,
                   command=self._on_remove).pack(pady=2)
        ttk.Separator(btn_col, orient="horizontal").pack(fill="x", pady=6)
        ttk.Button(btn_col, text="Add all",       width=10,
                   command=self._on_add_all).pack(pady=2)
        ttk.Button(btn_col, text="Add sig. only", width=10,
                   command=self._on_add_sig).pack(pady=2)
        ttk.Button(btn_col, text="Clear",         width=10,
                   command=self._on_clear).pack(pady=2)

        sel_frame = ttk.Frame(self)
        sel_frame.grid(row=1, column=3, rowspan=2, sticky="nsew")
        sel_frame.columnconfigure(0, weight=1)
        sel_frame.rowconfigure(0, weight=1)

        self.sel_list = tk.Listbox(sel_frame, selectmode="extended",
                                   exportselection=False, height=10)
        self.sel_list.grid(row=0, column=0, sticky="nsew")
        sel_sb = ttk.Scrollbar(sel_frame, orient="vertical",
                               command=self.sel_list.yview)
        sel_sb.grid(row=0, column=1, sticky="ns")
        self.sel_list.configure(yscrollcommand=sel_sb.set)

        opts = ttk.Frame(self)
        opts.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        ttk.Checkbutton(
            opts,
            text="Only draw significant pairs (respect \u03b1)",
            variable=self.only_significant,
        ).pack(side="left")
        self._status = ttk.Label(opts, text="", foreground="#556077")
        self._status.pack(side="right")

        ttk.Button(opts, text="Refresh from data",
                   command=self.refresh_pairs).pack(side="right", padx=(8, 8))

    # -- public API ------------------------------------------------------
    def refresh_pairs(self):
        """Re-read categories from the callback and rebuild available list.
        Selected tokens still present remain selected."""
        cats = self._get_cats() or []
        self._tokens = build_pair_tokens(cats)
        # Keep only still-valid selections.
        valid = set(self._tokens)
        self._selected = [t for t in self._selected if t in valid]
        self._apply_filter()
        self._render_selected()
        self._sync_var()
        self._update_status()

    def get_selected_tokens(self) -> List[str]:
        return list(self._selected)

    def set_selected_tokens(self, tokens: Iterable[str]):
        valid = set(self._tokens)
        self._selected = [norm_token(*t.split("\n", 1)) for t in tokens
                          if "\n" in t and norm_token(*t.split("\n", 1)) in valid]
        self._render_selected()
        self._sync_var()

    def report_skipped(self, skipped: List[dict]):
        """Called from the plotting code after drawing. Shows the user why
        any selected pairs were not rendered."""
        if not skipped:
            self._status.configure(text=f"{len(self._selected)} pair(s) drawn.")
            return
        summary = "\n".join(f"  \u2022 {token_to_display(s['token'])}  \u2014  {s['reason']}"
                            for s in skipped[:20])
        more = "" if len(skipped) <= 20 else f"\n  ... and {len(skipped) - 20} more"
        messagebox.showwarning(
            "Some comparisons were skipped",
            f"{len(skipped)} selected pair(s) could not be drawn:\n\n{summary}{more}",
        )
        self._status.configure(text=f"{len(skipped)} skipped \u2014 see warning.")

    # -- internals -------------------------------------------------------
    def _apply_filter(self):
        needle = self._filter_var.get().strip().lower()
        selected = set(self._selected)
        self.avail_list.delete(0, "end")
        for tok in self._tokens:
            if tok in selected:
                continue
            disp = token_to_display(tok)
            if needle and needle not in disp.lower():
                continue
            self.avail_list.insert("end", disp)

    def _render_selected(self):
        self.sel_list.delete(0, "end")
        for tok in self._selected:
            self.sel_list.insert("end", token_to_display(tok))

    def _sync_var(self):
        self.selected_var.set(",".join(self._selected))

    def _update_status(self):
        n_avail = len(self._tokens) - len(self._selected)
        self._status.configure(text=f"{n_avail} available, {len(self._selected)} selected.")

    def _on_add(self):
        picks = [self.avail_list.get(i) for i in self.avail_list.curselection()]
        added = 0
        for disp in picks:
            tok = display_to_token(disp)
            if tok not in self._selected:
                self._selected.append(tok); added += 1
        if added:
            self._apply_filter(); self._render_selected()
            self._sync_var(); self._update_status()

    def _on_remove(self):
        picks = {self.sel_list.get(i) for i in self.sel_list.curselection()}
        if not picks:
            return
        self._selected = [t for t in self._selected
                          if token_to_display(t) not in picks]
        self._apply_filter(); self._render_selected()
        self._sync_var(); self._update_status()

    def _on_add_all(self):
        for tok in self._tokens:
            if tok not in self._selected:
                self._selected.append(tok)
        self._apply_filter(); self._render_selected()
        self._sync_var(); self._update_status()

    def _on_add_sig(self):
        alpha = self._get_alpha()
        prs = self._get_pairs() or []
        sig_keys = set()
        for res in prs:
            p = _padj(res)
            if p is None or p > alpha: continue
            g1, g2 = res.get("ref"), res.get("group")
            if g1 is None or g2 is None: continue
            sig_keys.add(norm_token(g1, g2))
        if not sig_keys:
            messagebox.showinfo(
                "Add significant",
                f"No significant pairs at alpha={alpha:g} in the last analysis."
            )
            return
        added = 0
        for tok in self._tokens:
            if tok in sig_keys and tok not in self._selected:
                self._selected.append(tok); added += 1
        self._apply_filter(); self._render_selected()
        self._sync_var(); self._update_status()
        self._status.configure(text=f"Added {added} significant pair(s).")

    def _on_clear(self):
        if not self._selected: return
        self._selected.clear()
        self._apply_filter(); self._render_selected()
        self._sync_var(); self._update_status()


# ---------------------------------------------------------------------------
# Small self-test (run:  python significance_selector.py)
# ---------------------------------------------------------------------------

# ===== END inlined significance_selector.py =====
# deps 
try: 
    from statsmodels.stats.multicomp import pairwise_tukeyhsd 
    _HAS_TUKEY = True 
except Exception: 
    _HAS_TUKEY = False 
try: 
    import scikit_posthocs as sp 
    _HAS_SCPH = True 
except Exception: 
    _HAS_SCPH = False 
try: 
    from statsmodels.stats.diagnostic import lilliefors 
    _HAS_LILLIEFORS = True 
except Exception: 
    _HAS_LILLIEFORS = False 
try: 
    import statsmodels.api as sm 
    from statsmodels.formula.api import ols 
    _HAS_SM = True 
except Exception: 
    _HAS_SM = False 
# Tkinter GUI 
import tkinter as tk 
from tkinter import ttk, filedialog, messagebox, colorchooser 

# ---------------------------------------------------------------------
# Light Dust Blue theme helper (NEW)
# ---------------------------------------------------------------------

# --- Modern stylish theme (merged in by gui_style_upgrade) ---
def apply_light_dust_blue_theme(root: "tk.Tk"):
    """
    Modern slate-indigo theme. Kept under the original name so every existing
    call site picks it up automatically. White entries/comboboxes, padded
    buttons with hover/press states, clean notebook tabs, polished Treeview.
    """
    import sys
    from tkinter import ttk, font as tkfont

    P = {
        # Calm light palette: soft grey canvas, white cards, lavender accent
        "bg":          "#F6F6F9",
        "surface":     "#FFFFFF",
        "surface_alt": "#F1F1F6",
        "border":      "#E1E1EA",
        "border_soft": "#ECECF2",
        "fg":          "#33354A",
        "fg_muted":    "#8C8EA3",
        "accent":      "#8E8FD6",
        "accent_hov":  "#9FA0DE",
        "accent_act":  "#7778C6",
        "accent_fg":   "#FFFFFF",
        "accent_soft": "#EEEEFA",
        "danger":      "#D9534F",
        "success":     "#3FA37C",
        "tab_bg":      "#F1F1F6",
        "tab_sel":     "#FFFFFF",
        "grey_border": "#D6D6E0",
        "grey_thumb":  "#C9CAD8",
        "grey_thumb_hov": "#A9AAC2",
        "grey_trough": "#F3F3F8",
    }


    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    # ---- Fonts ----
    family = "Segoe UI"
    if sys.platform == "darwin":
        family = "SF Pro Text"
    elif sys.platform.startswith("linux"):
        for cand in ("Inter", "Ubuntu", "Cantarell", "DejaVu Sans"):
            try:
                tkfont.Font(family=cand); family = cand; break
            except Exception:
                continue
    for fn in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
        try: tkfont.nametofont(fn).configure(family=family, size=10)
        except Exception: pass
    try: tkfont.nametofont("TkHeadingFont").configure(family=family, size=10, weight="bold")
    except Exception: pass
    heading_font = (family, 10, "bold")
    subheading_font = (family, 9, "bold")
    title_font   = (family, 17, "bold")

    # ---- Root + plain tk widget defaults ----
    root.configure(background=P["bg"])
    try:
        root.option_add("*Font", tkfont.nametofont("TkDefaultFont"))
        root.option_add("*selectBackground", P["accent"])
        root.option_add("*selectForeground", P["accent_fg"])
        root.option_add("*Listbox.background", P["surface"])
        root.option_add("*Listbox.foreground", P["fg"])
        root.option_add("*Listbox.selectBackground", P["accent"])
        root.option_add("*Listbox.selectForeground", P["accent_fg"])
        root.option_add("*Listbox.borderWidth", 0)
        root.option_add("*Listbox.highlightThickness", 1)
        root.option_add("*Listbox.highlightBackground", P["border"])
        root.option_add("*Text.background", P["surface"])
        root.option_add("*Text.foreground", P["fg"])
        root.option_add("*Text.borderWidth", 1)
        root.option_add("*Text.highlightThickness", 0)
        root.option_add("*Menu.background", P["surface"])
        root.option_add("*Menu.foreground", P["fg"])
        root.option_add("*Menu.activeBackground", P["accent"])
        root.option_add("*Menu.activeForeground", P["accent_fg"])
        root.option_add("*TCombobox*Listbox.background", P["surface"])
        root.option_add("*TCombobox*Listbox.foreground", P["fg"])
        root.option_add("*TCombobox*Listbox.selectBackground", P["accent"])
        root.option_add("*TCombobox*Listbox.selectForeground", P["accent_fg"])
        root.option_add("*TCombobox*Listbox.borderWidth", 0)
    except Exception:
        pass

    # ---- ttk base ----
    style.configure(".", background=P["bg"], foreground=P["fg"],
                    fieldbackground=P["surface"], bordercolor=P["border"],
                    lightcolor=P["border"], darkcolor=P["border"])

    # Frames / labels
    style.configure("TFrame", background=P["bg"])
    style.configure("Card.TFrame", background=P["surface"], relief="flat", borderwidth=1)
    style.configure("Toolbar.TFrame", background=P["surface_alt"])
    style.configure("TLabel", background=P["bg"], foreground=P["fg"])
    style.configure("Muted.TLabel", background=P["bg"], foreground=P["fg_muted"])
    style.configure("Heading.TLabel", background=P["bg"], foreground=P["fg"], font=heading_font)
    style.configure("Title.TLabel", background=P["bg"], foreground=P["accent"], font=title_font)
    style.configure("TLabelframe", background=P["bg"], foreground=P["accent"],
                    bordercolor=P["grey_border"], relief="solid", borderwidth=1,
                    padding=(10, 8))
    style.configure("TLabelframe.Label", background=P["bg"], foreground=P["accent"],
                    font=(family, 9, "bold"), padding=(6, 0))

    style.configure("TSeparator", background=P["border"])

    # Buttons
    style.configure("TButton",
                    background=P["surface"], foreground=P["fg"],
                    bordercolor=P["border"], lightcolor=P["surface"],
                    darkcolor=P["border"], focusthickness=0,
                    padding=(14, 7), relief="flat")
    style.map("TButton",
              background=[("active", P["surface_alt"]), ("pressed", P["border"])],
              foreground=[("disabled", P["fg_muted"])])
    style.configure("Accent.TButton",
                    background=P["accent"], foreground=P["accent_fg"],
                    bordercolor=P["accent"], lightcolor=P["accent"],
                    darkcolor=P["accent"], padding=(14, 7), relief="flat")
    style.map("Accent.TButton",
              background=[("active", P["accent_hov"]), ("pressed", P["accent_act"])])
    style.configure("Danger.TButton",
                    background=P["danger"], foreground="#FFFFFF",
                    bordercolor=P["danger"], padding=(12, 6), relief="flat")
    style.map("Danger.TButton",
              background=[("active", "#C92A2A"), ("pressed", "#A51111")])

    # Entries / Combobox / Spinbox  → white field, indigo focus ring
    for w in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(w,
                        fieldbackground=P["surface"], background=P["surface"],
                        foreground=P["fg"], bordercolor=P["border"],
                        lightcolor=P["border"], darkcolor=P["border"],
                        padding=5, relief="flat")
        style.map(w,
                  fieldbackground=[("readonly", P["surface"]), ("disabled", P["surface_alt"])],
                  foreground=[("disabled", P["fg_muted"])],
                  bordercolor=[("focus", P["accent"])],
                  lightcolor=[("focus", P["accent"])],
                  darkcolor=[("focus", P["accent"])])
    # Keep combobox selection white-on-dark-text like original
    style.map("TCombobox",
              selectbackground=[("readonly", P["surface"]), ("!readonly", P["surface"])],
              selectforeground=[("readonly", P["fg"]),      ("!readonly", P["fg"])])

    # Checks / radios
    for w in ("TCheckbutton", "TRadiobutton"):
        style.configure(w, background=P["bg"], foreground=P["fg"],
                        focuscolor=P["bg"], padding=2)
        style.map(w, background=[("active", P["bg"])],
                  foreground=[("disabled", P["fg_muted"])])

    # Treeview
    style.configure("Treeview",
                    background=P["surface"], fieldbackground=P["surface"],
                    foreground=P["fg"], bordercolor=P["border"],
                    rowheight=28, borderwidth=0)
    style.configure("Treeview.Heading",
                    background=P["surface_alt"], foreground=P["fg"],
                    font=heading_font, relief="flat", padding=(8, 6))
    style.map("Treeview",
              background=[("selected", P["accent"])],
              foreground=[("selected", P["accent_fg"])])
    style.map("Treeview.Heading", background=[("active", P["border"])])

    # Notebook
    style.configure("TNotebook", background=P["bg"], borderwidth=0,
                    tabmargins=(8, 6, 8, 0))
    style.configure("TNotebook.Tab",
                    background=P["tab_bg"], foreground=P["fg_muted"],
                    padding=(18, 9), borderwidth=0, font=(family, 10, "bold"))
    style.map("TNotebook.Tab",
              background=[("selected", P["tab_sel"]), ("active", P["surface_alt"])],
              foreground=[("selected", P["accent"]), ("active", P["fg"])],
              expand=[("selected", (1, 1, 1, 0))])

    # Scrollbars / Progressbar / Scale / Paned
    style.configure("Vertical.TScrollbar",
                    background=P["grey_thumb"], troughcolor=P["grey_trough"],
                    bordercolor=P["grey_trough"], arrowcolor=P["fg"],
                    gripcount=0, relief="flat")
    style.configure("Horizontal.TScrollbar",
                    background=P["grey_thumb"], troughcolor=P["grey_trough"],
                    bordercolor=P["grey_trough"], arrowcolor=P["fg"],
                    gripcount=0, relief="flat")
    style.map("Vertical.TScrollbar",
              background=[("active", P["grey_thumb_hov"]), ("pressed", P["grey_thumb_hov"])])
    style.map("Horizontal.TScrollbar",
              background=[("active", P["grey_thumb_hov"]), ("pressed", P["grey_thumb_hov"])])

    style.configure("Horizontal.TProgressbar",
                    background=P["accent"], troughcolor=P["surface_alt"],
                    bordercolor=P["border"], lightcolor=P["accent"],
                    darkcolor=P["accent"])
    style.configure("TScale", background=P["bg"], troughcolor=P["surface_alt"])
    style.configure("TPanedwindow", background=P["bg"])
    style.configure("Sash", sashthickness=6, background=P["border"])

    # Windows: enable native immersive title bar where supported
    if sys.platform == "win32":
        try:
            import ctypes
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, 20, ctypes.byref(ctypes.c_int(0)), ctypes.sizeof(ctypes.c_int)
            )
        except Exception:
            pass




# ---------------------------------------------------------------------
# I/O helpers

# ---------------------------------------------------------------------
# Integrated Results Panel (NEW)
# ---------------------------------------------------------------------
import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:
    pass
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk,
)

# ---------------------------------------------------------------------------
# GraphPad Prism-style defaults (clean, publication-quality look)
# ---------------------------------------------------------------------------
# Prism-like palette: clear, saturated hues that stay distinct when lightened
PRISM_PALETTE = [
    "#2E6FD8",  # blue
    "#E0393E",  # red
    "#23A35A",  # green
    "#8E44C9",  # purple
    "#F28C28",  # orange
    "#1BA8B8",  # teal
    "#C2185B",  # magenta
    "#7A5C3E",  # brown
    "#5D6D7E",  # slate
    "#B7950B",  # ochre
]

# ---------------------------------------------------------------------------
# GraphPad Prism colour schemes (named after Prism's built-in schemes; hex
# values matched by eye, since GraphPad doesn't publish exact values).
# The colour pickers only offer swatches from these schemes.
# ---------------------------------------------------------------------------
PRISM_SCHEMES: Dict[str, List[str]] = {
    # Main scheme: the soft Prism look (bars are drawn 50% lighter, points full).
    "Classic": [
                # base hues
                "#2E6FD8", "#E0393E", "#23A35A", "#8E44C9", "#F28C28", "#1BA8B8", "#C2185B", "#7A5C3E",
                "#3A9AD9", "#F06A4D", "#7CB82F", "#5B5FC7", "#D4A017", "#A33E8F", "#2E8B7A", "#5D6D7E",
                # lighter nuances
                "#6D9AE4", "#E97478", "#65BF8C", "#B07CD9", "#F6AE68", "#5FC2CD", "#D45D8C", "#A28D78",
                "#75B8E4", "#F49782", "#A3CD6D", "#8C8FD8", "#E1BC5D", "#BF78B1", "#6DAEA2", "#8E99A5",
                # deeper nuances
                "#2253A2", "#A82B2E", "#1A7A44", "#6A3397", "#B6691E", "#147E8A", "#921244", "#5C452E",
                "#2C74A3", "#B4503A", "#5D8A23", "#444795", "#9F7811", "#7A2E6B", "#22685C", "#46525E"],
    "Floral": ["#4A6FE3", "#8E5EC9", "#D6476B", "#3FA66B",
               "#8BA2EE", "#B99BDD", "#E88FA5", "#86C9A0",
               "#2C4AA8", "#5E3594", "#9E2346", "#21714A"],
    "Colorblind Safe": ["#000000", "#E69F00", "#56B4E9", "#009E73",
                        "#F0E442", "#0072B2", "#D55E00", "#CC79A7"],
    "Waves": ["#0F2C5C", "#2F5D8C", "#7FA7C9", "#D9CDB2",
              "#1B4965", "#5A6E7F", "#A8BFD3", "#F1E9D7"],
    "Pearl": ["#1F3A68", "#F2C94C", "#3D2B1F", "#7A8FA6",
              "#B8860B", "#E8DCC2", "#5C4033", "#C9B79C"],
    "Pastels": ["#A6CEE3", "#FB9A99", "#B2DF8A", "#CAB2D6",
                "#FDBF6F", "#FFFF99", "#8DD3C7", "#FCCDE5"],
    "Earth Tones": ["#8C510A", "#BF812D", "#DFC27D", "#80CDC1",
                    "#35978F", "#01665E", "#6B4226", "#A0522D"],
    "Grayscale": ["#000000", "#404040", "#707070", "#999999",
                  "#BFBFBF", "#D9D9D9"],
}
ACTIVE_SCHEME = {"name": "Classic"}


def active_palette() -> List[str]:
    return PRISM_SCHEMES.get(ACTIVE_SCHEME["name"]) or PRISM_SCHEMES["Classic"]


def set_active_scheme(name: str) -> None:
    if name in PRISM_SCHEMES:
        ACTIVE_SCHEME["name"] = name
        try:
            import matplotlib as _mpl_s
            _mpl_s.rcParams["axes.prop_cycle"] = _mpl_s.cycler(color=active_palette())
        except Exception:
            pass


def choose_scheme_color(parent, current: Optional[str] = None,
                        title: str = "Choose colour") -> Optional[str]:
    """Prism-style swatch picker: pick a scheme, then click one of its colours.
    Returns '#RRGGBB' or None if cancelled."""
    result = {"hex": None}
    top = tk.Toplevel(parent)
    top.title(title)
    top.resizable(False, False)
    try:
        top.transient(parent.winfo_toplevel())
    except Exception:
        pass
    top.configure(bg="#FFFFFF", padx=12, pady=10)

    head = tk.Frame(top, bg="#FFFFFF")
    head.pack(fill="x")
    tk.Label(head, text="Color scheme", bg="#FFFFFF", fg="#33354A").pack(side="left")
    scheme_var = tk.StringVar(value=ACTIVE_SCHEME["name"])
    cb = ttk.Combobox(head, textvariable=scheme_var, values=list(PRISM_SCHEMES),
                      state="readonly", width=18)
    cb.pack(side="left", padx=(8, 0))

    grid = tk.Frame(top, bg="#FFFFFF")
    grid.pack(pady=(10, 6))
    cur = (current or "").upper()

    def pick(hx):
        result["hex"] = hx.upper()
        top.destroy()

    def draw(*_):
        for w in grid.winfo_children():
            w.destroy()
        cols = 8
        for i, hx in enumerate(PRISM_SCHEMES[scheme_var.get()]):
            sel = hx.upper() == cur
            sw = tk.Frame(grid, width=34, height=34, bg=hx, cursor="hand2",
                          highlightthickness=3 if sel else 1,
                          highlightbackground="#33354A" if sel else "#D0D0DA")
            sw.grid(row=i // cols, column=i % cols, padx=3, pady=3)
            sw.bind("<Button-1>", lambda _e, h=hx: pick(h))

    cb.bind("<<ComboboxSelected>>", draw)
    draw()
    ttk.Button(top, text="Cancel", command=top.destroy).pack(anchor="e")
    top.bind("<Escape>", lambda _e: top.destroy())
    try:
        top.grab_set()
    except Exception:
        pass
    top.wait_window()
    return result["hex"]


def _mix(color, other, t):
    """Blend *color* toward *other* by t (0..1)."""
    import matplotlib.colors as _mc
    try:
        a = np.array(_mc.to_rgb(color)); b = np.array(_mc.to_rgb(other))
        return _mc.to_hex(a + (b - a) * float(t))
    except Exception:
        return color


def prism_fill(color):
    """Bar/box fill: the group colour lightened, like Prism's pastel columns."""
    return _mix(color, "#FFFFFF", 0.50)


def prism_dark(color):
    return _mix(color, "#000000", 0.25)


PRISM_INK = "#000000"

# Shared outline for points and bars/boxes/violins, set from the Style tab.
# mode: "None" (standard: no outlines), "Default" (Prism black outlines),
# "Custom" (one colour + width for all).
# OUTLINE_COLORS holds a per-group outline colour; a group that has one is
# outlined in that colour whatever the mode, so single bars can be outlined.
OUTLINE = {"mode": "None", "color": "#000000", "width": 1.0,
           "points": True, "bars": True}
OUTLINE_COLORS = {}  # per-group outline colour


def _outline(kind, default_color, default_width, group=None):
    """Return (edgecolor, linewidth) for kind 'points' or 'bars'."""
    if not OUTLINE.get(kind, True):
        return "none", 0.0
    mode = OUTLINE.get("mode", "None")
    shared_w = float(OUTLINE.get("width", 1.0))
    gc = OUTLINE_COLORS.get(group) if group is not None else None
    if gc:
        if mode == "Default" and default_width > 0:
            return gc, default_width
        return gc, (shared_w if shared_w > 0 else 1.0)
    if mode == "Default":
        return default_color, default_width
    if mode == "Custom":
        return OUTLINE.get("color", "#000000"), shared_w
    return "none", 0.0


def point_outline(default_color=None, default_width=0.8, group=None):
    return _outline("points", PRISM_INK if default_color is None else default_color, default_width, group)


def bar_outline(default_color=None, default_width=1.0, group=None):
    return _outline("bars", PRISM_INK if default_color is None else default_color, default_width, group)


def prism_xticklabels(ax, labels, positions=None, fontsize=None, col_width_in=None):
    """Bold category labels, horizontal when they fit (Prism default),
    angled 45 degrees only when they would collide."""
    labels = [str(l) for l in labels]
    if positions is None:
        positions = np.arange(len(labels))
    ax.set_xticks(positions)
    fs = float(fontsize or _mpl_rc("xtick.labelsize", 12))
    # Approx. width of one bold character in inches at this font size
    char_in = fs * 0.62 / 72.0
    longest = max((len(l) for l in labels), default=0)
    if col_width_in is None:
        try:
            w_in = ax.figure.get_size_inches()[0] * ax.get_position().width
            col_width_in = w_in / max(1, len(labels))
        except Exception:
            col_width_in = 0.6
    if longest * char_in <= col_width_in * 0.98:
        ax.set_xticklabels(labels, rotation=0, ha="center",
                           fontsize=fs, fontweight="bold")
    else:
        ax.set_xticklabels(labels, rotation=45, ha="right",
                           rotation_mode="anchor", fontsize=fs, fontweight="bold")


def _mpl_rc(key, default):
    try:
        import matplotlib as _m
        v = _m.rcParams.get(key, default)
        return float(v) if not isinstance(v, str) else default
    except Exception:
        return default


def prism_swarm_offsets(y, dot_w, dot_h, max_half):
    """Deterministic Prism-style scatter: points spread sideways only as much
    as needed to avoid overlapping, centred on the column.
    dot_w / dot_h are a dot's diameter in data units (x and y)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    out = np.zeros(n)
    if n == 0 or dot_w <= 0 or dot_h <= 0:
        return out
    order = np.argsort(y, kind="mergesort")
    placed_x, placed_y = [], []
    steps = [0.0]
    for k in range(1, 60):
        steps += [k * 0.5, -k * 0.5]
    for idx in order:
        yi = y[idx]
        px = np.asarray(placed_x); py = np.asarray(placed_y)
        near = np.abs(py - yi) < dot_h if len(py) else np.array([], bool)
        chosen = steps[-1] * dot_w
        for st in steps:
            cx = st * dot_w
            if not near.any():
                chosen = cx; break
            dx = (px[near] - cx) / dot_w
            dy = (py[near] - yi) / dot_h
            if np.all(dx * dx + dy * dy >= 0.98):
                chosen = cx; break
        out[idx] = chosen
        placed_x.append(chosen); placed_y.append(yi)
    spread = np.max(np.abs(out)) if n else 0
    if spread > max_half > 0:
        out *= max_half / spread
    return out


def _apply_graphpad_style():
    import matplotlib as _mpl
    # Pick a Prism-like sans font if available, else fall back gracefully
    _preferred = ["Arial", "Helvetica", "Helvetica Neue", "Liberation Sans",
                  "DejaVu Sans"]
    _mpl.rcParams.update({
        # Figure
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        # Fonts
        "font.family": "sans-serif",
        "font.sans-serif": _preferred,
        "font.size": 12,
        "font.weight": "bold",
        "mathtext.default": "bf",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.labelweight": "bold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 10,
        "legend.frameon": False,
        # Axes / spines  (Prism: only left + bottom, thick)
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 1.6,
        "axes.edgecolor": "#000000",
        "axes.titlepad": 10,
        "axes.labelpad": 6,
        "axes.axisbelow": True,
        # Ticks pointing out, thick
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "xtick.major.width": 1.6,
        "ytick.major.width": 1.6,
        "xtick.minor.width": 1.0,
        "ytick.minor.width": 1.0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        # No grid (Prism default)
        "axes.grid": False,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        # Lines & markers
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "lines.markeredgewidth": 1.0,
        "patch.linewidth": 1.2,
        "patch.edgecolor": "#222222",
        # Error bars
        "errorbar.capsize": 4,
        # Colour cycle (Prism-ish, colour-blind friendly)
        "axes.prop_cycle": _mpl.cycler(color=PRISM_SCHEMES["Classic"]),
    })

_apply_graphpad_style()


def _prettify_figure(fig):
    """Apply Prism-style polish to every axes in *fig* (idempotent, safe)."""
    try:
        for ax in fig.get_axes():
            has_custom = getattr(ax, "_has_custom_linewidth", False)
            # Hide top/right spines, thicken remaining ones
            for side in ("top", "right"):
                if side in ax.spines:
                    ax.spines[side].set_visible(False)
            if not has_custom:
                for side in ("left", "bottom"):
                    if side in ax.spines:
                        ax.spines[side].set_linewidth(1.6)
                        ax.spines[side].set_color("#000000")
                # Ticks: outward, thick
                ax.tick_params(axis="both", which="major",
                               direction="out", length=6, width=1.6,
                               colors="#222222", pad=5)
                ax.tick_params(axis="both", which="minor",
                               direction="out", length=3, width=1.0,
                               colors="#222222")
            # Prism: every label and number in bold
            try:
                for _t in ax.get_xticklabels() + ax.get_yticklabels():
                    _t.set_fontweight("bold")
            except Exception:
                pass
            try:
                ax.xaxis.label.set_fontweight("bold")
                ax.yaxis.label.set_fontweight("bold")
                if ax.get_title():
                    ax.title.set_fontweight("bold")
            except Exception:
                pass
            # Legend: no frame
            leg = ax.get_legend()
            if leg is not None:
                leg.set_frame_on(False)
    except Exception:
        pass


_RESULTS_PANEL = None  # set when the integrated GUI is built


def _fmt_cell(v):
    try:
        if isinstance(v, float):
            if pd.isna(v):
                return ""
            return f"{v:.4g}"
    except Exception:
        pass
    return "" if v is None else str(v)



def _attach_pan_zoom(canvas, fig):
    """Cursor-anchored scroll zoom + Shift/middle drag pan + double-click reset
    + keypad controls (arrows / numpad 2468 pan, + / - / numpad zoom, 0 reset).
    Bar-style axes keep their y=0 baseline locked to the x-axis while zooming/panning."""
    state = {"home": None, "pan": None, "baseline": {}}
    widget = canvas.get_tk_widget()

    def _has_bars(ax):
        try:
            return any(getattr(container, "patches", None) for container in ax.containers)
        except Exception:
            return False

    def _baseline_for(ax, ylim=None):
        """Lock bar graphs whose lower y-limit starts at/near 0 to y=0."""
        try:
            if ax in state["baseline"]:
                return state["baseline"].get(ax)
            if ylim is None:
                ylim = ax.get_ylim()
            y0, y1 = float(ylim[0]), float(ylim[1])
            rng = abs(y1 - y0) or 1.0
            baseline = 0.0 if _has_bars(ax) and abs(y0) <= rng * 0.02 else None
            state["baseline"][ax] = baseline
            return baseline
        except Exception:
            return None

    def _apply_limits(ax, xlim, ylim):
        ax.set_xlim(*xlim)
        baseline = _baseline_for(ax, ylim)
        if baseline is None:
            ax.set_ylim(*ylim)
            return
        lo, hi = float(ylim[0]), float(ylim[1])
        if hi <= baseline:
            hi = baseline + max(abs(hi - lo), 1e-9)
        ax.set_ylim(baseline, hi)

    def _save_home():
        try:
            state["home"] = [(ax, ax.get_xlim(), ax.get_ylim()) for ax in fig.axes]
            state["baseline"] = {}
            for ax, _xl, yl in state["home"]:
                _baseline_for(ax, yl)
        except Exception:
            state["home"] = None
    try:
        widget.after(60, _save_home)
    except Exception:
        _save_home()

    # Freeze axes positions so pan/zoom cannot re-flow the layout and push
    # bars away from their axis. Constrained/tight layout runs once, then off.
    def _freeze_layout():
        try:
            fig.canvas.draw()
            fig.set_layout_engine("none")
        except Exception:
            try:
                fig.set_tight_layout(False)
            except Exception:
                pass
    try:
        widget.after(80, _freeze_layout)
    except Exception:
        _freeze_layout()

    def _ax_at(event):
        if getattr(event, "inaxes", None) is not None:
            return event.inaxes
        for ax in fig.axes:
            try:
                if ax.get_visible() and ax.bbox.contains(event.x, event.y):
                    return ax
            except Exception:
                continue
        return None

    def _current_ax():
        # Prefer the axis under the pointer; else the first visible axis.
        try:
            x = widget.winfo_pointerx() - widget.winfo_rootx()
            y = widget.winfo_pointery() - widget.winfo_rooty()
            # Tk y is top-down; matplotlib bbox y is bottom-up
            h = widget.winfo_height()
            for ax in fig.axes:
                if ax.get_visible() and ax.bbox.contains(x, h - y):
                    return ax
        except Exception:
            pass
        return fig.axes[0] if fig.axes else None

    def _zoom_ax(ax, factor, xdata=None, ydata=None):
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        if xdata is None:
            xdata = 0.5 * (x0 + x1)
        if ydata is None:
            ydata = 0.5 * (y0 + y1)
        new_xlim = (xdata - (xdata - x0) * factor, xdata + (x1 - xdata) * factor)
        baseline = _baseline_for(ax, (y0, y1))
        if baseline is None:
            new_ylim = (ydata - (ydata - y0) * factor, ydata + (y1 - ydata) * factor)
        else:
            new_ylim = (baseline, baseline + (y1 - baseline) * factor)
        _apply_limits(ax, new_xlim, new_ylim)
        canvas.draw_idle()

    def _pan_ax(ax, fx, fy):
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        dx = (x1 - x0) * fx
        dy = (y1 - y0) * fy
        baseline = _baseline_for(ax, (y0, y1))
        if baseline is None:
            new_ylim = (y0 + dy, y1 + dy)
        else:
            new_ylim = (baseline, max(baseline + 1e-9, y1 + dy))
        _apply_limits(ax, (x0 + dx, x1 + dx), new_ylim)
        canvas.draw_idle()

    def _reset():
        if not state["home"]:
            return
        for ax, xl, yl in state["home"]:
            _apply_limits(ax, xl, yl)
        canvas.draw_idle()

    def on_scroll(event):
        ax = _ax_at(event)
        if ax is None:
            return
        base = 1.2
        factor = 1.0 / base if event.button == "up" else base
        try:
            xdata, ydata = ax.transData.inverted().transform((event.x, event.y))
        except Exception:
            xdata = ydata = None
        _zoom_ax(ax, factor, xdata, ydata)

    def on_press(event):
        # Give the canvas keyboard focus on any click so keypad controls work.
        try:
            widget.focus_set()
        except Exception:
            pass
        is_pan = (event.button == 2) or (
            event.button == 1 and isinstance(event.key, str) and "shift" in event.key
        )
        if not is_pan:
            return
        ax = _ax_at(event)
        if ax is None:
            return
        state["pan"] = (ax, event.x, event.y, ax.get_xlim(), ax.get_ylim())

    def on_motion(event):
        if state["pan"] is None or event.x is None:
            return
        ax, x0, y0, xlim, ylim = state["pan"]
        try:
            inv = ax.transData.inverted()
            p0 = inv.transform((x0, y0))
            p1 = inv.transform((event.x, event.y))
        except Exception:
            return
        dx, dy = p0[0] - p1[0], p0[1] - p1[1]
        baseline = _baseline_for(ax, ylim)
        if baseline is None:
            new_ylim = (ylim[0] + dy, ylim[1] + dy)
        else:
            new_ylim = (baseline, max(baseline + 1e-9, ylim[1] + dy))
        _apply_limits(ax, (xlim[0] + dx, xlim[1] + dx), new_ylim)
        canvas.draw_idle()

    def on_release(event):
        state["pan"] = None
        if getattr(event, "dblclick", False):
            _reset()

    def on_key(event):
        ax = _current_ax()
        if ax is None:
            return
        k = (event.keysym or "").lower()
        step = 0.1  # 10% of current view per keypress
        if k in ("left", "kp_left", "kp_4"):
            _pan_ax(ax, -step, 0)
        elif k in ("right", "kp_right", "kp_6"):
            _pan_ax(ax, step, 0)
        elif k in ("up", "kp_up", "kp_8"):
            _pan_ax(ax, 0, step)
        elif k in ("down", "kp_down", "kp_2"):
            _pan_ax(ax, 0, -step)
        elif k in ("plus", "kp_add", "equal"):
            _zoom_ax(ax, 1.0 / 1.2)
        elif k in ("minus", "kp_subtract", "underscore"):
            _zoom_ax(ax, 1.2)
        elif k in ("0", "kp_0", "home"):
            _reset()

    canvas.mpl_connect("scroll_event", on_scroll)
    canvas.mpl_connect("button_press_event", on_press)
    canvas.mpl_connect("motion_notify_event", on_motion)
    canvas.mpl_connect("button_release_event", on_release)

    # Tk-level key bindings — matplotlib's key_press_event doesn't fire for
    # every numpad key on every backend, so bind directly on the widget.
    try:
        widget.configure(takefocus=1)
        widget.bind("<Enter>", lambda e: widget.focus_set(), add="+")
        widget.bind("<Key>", on_key, add="+")
    except Exception:
        pass


# =====================================================================
# GraphPad-style figure geometry + page zoom
# ---------------------------------------------------------------------
# Prism keeps the AXES a fixed physical size (inches) and lets the page
# grow around it.  Significance brackets are spaced in POINTS (like text),
# not in data units, so adding comparisons never squashes the bars.
# Zooming magnifies the whole page (lines, text, dots scale together);
# it never changes the axis range.
# =====================================================================
PRISM_AXIS_H_IN = 2.2      # length of the Y axis (data part), inches
PRISM_COL_W_IN = 0.50      # horizontal space per column, inches
PRISM_LW = 1.0             # default line thickness (axes, bars, error bars, brackets), pt
PRISM_TICK_LEN = 4.0       # tick length, pt
PRISM_BRACKET_GAP_PT = 5.0   # air between highest point under a bracket and its legs
PRISM_BRACKET_LEG_PT = 4.0   # length of the downward end ticks
PRISM_BRACKET_CLEAR_PT = 2.5 # air between one label and the next bracket's legs


def prism_fix_axes_size(fig, ax, ax_w_in, ax_h_in, pad_in=0.06):
    """Give `ax` an exact physical size and size the figure around everything
    drawn (tick labels, rotated labels, brackets above the axes, legends).
    Works like Prism: axis lengths are fixed, the page grows to fit."""
    try:
        fig.set_layout_engine("none")
    except Exception:
        try:
            fig.set_tight_layout(False)
        except Exception:
            pass
    # Generous temporary page so nothing is clipped while measuring
    tmp_l, tmp_b = 3.0, 3.0
    tmp_w, tmp_h = ax_w_in + 6.0, ax_h_in + 8.0
    fig.set_size_inches(tmp_w, tmp_h, forward=False)
    ax.set_position([tmp_l / tmp_w, tmp_b / tmp_h, ax_w_in / tmp_w, ax_h_in / tmp_h])
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tb = fig.get_tightbbox(r)          # inches
    left = max(0.0, tmp_l - tb.x0)
    bottom = max(0.0, tmp_b - tb.y0)
    right = max(0.0, tb.x1 - (tmp_l + ax_w_in))
    top = max(0.0, tb.y1 - (tmp_b + ax_h_in))
    W = left + ax_w_in + right + 2 * pad_in
    H = bottom + ax_h_in + top + 2 * pad_in
    fig.set_size_inches(W, H, forward=False)
    ax.set_position([(left + pad_in) / W, (bottom + pad_in) / H, ax_w_in / W, ax_h_in / H])
    fig._prism_fixed = True
    fig._prism_fit = True
    fig._prism_size = (W, H)
    return W, H


def prism_layout_brackets(brackets, col_tops, ax_h_in, y_min, y_max, sig_fs,
                          text_labels, gap_mult=1.0, step_mult=1.0, leg_mult=1.0):
    """Place brackets with Prism spacing measured in points.
    brackets: list of dicts with x1, x2, text.  col_tops[i]: highest drawn
    point of column i (data units).  Returns list of dicts with y_line and
    leg (both data units)."""
    dpp = float(y_max - y_min) / max(1e-9, ax_h_in * 72.0)   # data units per point
    leg_pt = PRISM_BRACKET_LEG_PT * leg_mult
    gap_pt = PRISM_BRACKET_GAP_PT * gap_mult

    def _label_ink_pt(text):
        t = str(text)
        if set(t) <= {"*"}:
            return 0.80 * (sig_fs + 2)          # asterisks sit low and are short
        return 1.5 + 0.95 * sig_fs              # cap height of a p-value / "ns"

    col_tops = np.asarray(col_tops, dtype=float)
    comps = sorted(brackets, key=lambda c: (abs(c["x2"] - c["x1"]), min(c["x1"], c["x2"])))
    placed = []
    for c in comps:
        lo, hi = sorted([int(round(c["x1"])), int(round(c["x2"]))])
        lo = max(lo, 0); hi = min(hi, len(col_tops) - 1)
        span_top = float(np.nanmax(col_tops[lo:hi + 1])) if hi >= lo else float(y_max)
        y = span_top + (gap_pt + leg_pt) * dpp
        a1, a2 = sorted([c["x1"], c["x2"]])
        for b in placed:
            b1, b2 = sorted([b["x1"], b["x2"]])
            if not (a2 < b1 - 1e-9 or b2 < a1 - 1e-9):
                step = (_label_ink_pt(b["text"]) + PRISM_BRACKET_CLEAR_PT + leg_pt) * step_mult
                y = max(y, b["y_line"] + step * dpp)
        placed.append({**c, "y_line": y, "leg": leg_pt * dpp, "dpp": dpp})
    return placed


class FigurePageView(ttk.Frame):
    """GraphPad-style graph viewer (rebuilt from scratch).

    How it works
    ------------
    The figure is drawn OFF-SCREEN with matplotlib's Agg renderer at
    dpi = screen-ppi x zoom and shown as a picture of a white page on a
    grey desk.  Nothing on screen can resize the figure, so the page keeps
    the exact physical size the plot code gave it (fixed axis lengths,
    1 pt lines, brackets in points), at every zoom level, and the saved
    file is identical to what you see.

    Controls
    --------
    Mouse wheel (or Ctrl+wheel) : zoom in/out around the cursor
    Shift+wheel                 : scroll sideways
    Drag (left/middle button)   : move the page
    Double-click                : fit page to window
    Toolbar                     : -  zoom box  +  Fit  100%  Save
    Keyboard                    : Ctrl + / Ctrl - / Ctrl 0 (fit) / Ctrl 1 (100%)
    100 % = real printed size on a correctly calibrated screen.
    """

    ZOOM_PRESETS = ("Fit page", "25%", "50%", "75%", "100%", "125%", "150%",
                    "200%", "300%", "400%", "600%", "800%")
    MIN_ZOOM = 0.25
    MAX_ZOOM = 8.0
    MAX_SIDE_PX = 7000          # largest picture we ever render
    MAX_AREA_PX = 30_000_000
    DESK = "#DADCE3"
    MARGIN = 22                 # desk around the page, px
    WHEEL_STEP = 1.12           # zoom factor per wheel notch

    def __init__(self, master, fig):
        super().__init__(master)
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.fig = fig
        # Put back the size the plot code chose (a pop-up window may have
        # resized the figure before it reached us).
        size = getattr(fig, "_prism_size", None)
        if size:
            fig.set_size_inches(size[0], size[1], forward=False)
        self.w_in, self.h_in = [float(v) for v in fig.get_size_inches()]
        self._base_dpi = float(fig.get_dpi())
        # Own off-screen canvas: no Tk widget is attached to the figure.
        self.canvas = FigureCanvasAgg(fig)

        self.mode = "fit"           # "fit" or "manual"
        self.zoom = 1.0
        self._photo = None
        self._photo_zoom = None
        self._origin = (0, 0)       # top-left of the page on the scroll canvas
        self._scale = 96.0          # displayed pixels per inch
        self._job = None
        self._anchor = None
        self._resize_job = None

        self._build_toolbar()
        self._build_desk()
        self._bind_events()

    # ------------------------------------------------------------ UI
    def _build_toolbar(self):
        bar = ttk.Frame(self, padding=(6, 4))
        bar.pack(side="top", fill="x")

        def btn(text, cmd, width=3):
            b = ttk.Button(bar, text=text, command=cmd, width=width)
            b.pack(side="left", padx=1)
            return b

        btn("-", lambda: self.step_zoom(-1))
        self._zoom_var = tk.StringVar(value="Fit page")
        self._zoom_box = ttk.Combobox(bar, textvariable=self._zoom_var,
                                      values=self.ZOOM_PRESETS, width=12)
        self._zoom_box.pack(side="left", padx=2)
        self._zoom_box.bind("<<ComboboxSelected>>", self._on_zoom_box)
        self._zoom_box.bind("<Return>", self._on_zoom_box)
        self._zoom_box.bind("<KP_Enter>", self._on_zoom_box)
        btn("+", lambda: self.step_zoom(+1))
        btn("Fit", self.fit, width=4)
        btn("100%", lambda: self.set_zoom(1.0), width=5)
        ttk.Label(bar, text="   Wheel: zoom  |  Drag: move  |  Double-click: fit",
                  foreground="#8C8EA3").pack(side="left", padx=6)
        ttk.Button(bar, text="Save graph...", command=self.save).pack(side="right", padx=2)
        cm_w, cm_h = self.w_in * 2.54, self.h_in * 2.54
        ttk.Label(bar, text=f"Page {cm_w:.1f} x {cm_h:.1f} cm",
                  foreground="#8C8EA3").pack(side="right", padx=8)

    def _build_desk(self):
        body = tk.Frame(self, bg=self.DESK, highlightthickness=0, bd=0)
        body.pack(side="top", fill="both", expand=True)
        sc = tk.Canvas(body, bg=self.DESK, highlightthickness=0, bd=0,
                       xscrollincrement=1, yscrollincrement=1, takefocus=1)
        self.vbar = ttk.Scrollbar(body, orient="vertical", command=sc.yview)
        self.hbar = ttk.Scrollbar(body, orient="horizontal", command=sc.xview)
        sc.configure(yscrollcommand=self.vbar.set, xscrollcommand=self.hbar.set)
        sc.grid(row=0, column=0, sticky="nsew")
        self.vbar.grid(row=0, column=1, sticky="ns")
        self.hbar.grid(row=1, column=0, sticky="we")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.sc = sc
        self._shadow = sc.create_rectangle(0, 0, 0, 0, fill="#B4B7C3", outline="")
        self._paper = sc.create_rectangle(0, 0, 0, 0, fill="#FFFFFF", outline="#A3A6B2")
        self._img = sc.create_image(0, 0, anchor="nw")

    def _bind_events(self):
        sc = self.sc
        sc.bind("<MouseWheel>", self._on_wheel)
        sc.bind("<Button-4>", lambda e: self._on_wheel(e, +1))
        sc.bind("<Button-5>", lambda e: self._on_wheel(e, -1))
        sc.bind("<Shift-Button-4>", lambda e: self._scroll_x(-1))
        sc.bind("<Shift-Button-5>", lambda e: self._scroll_x(+1))
        for b in ("1", "2"):
            sc.bind(f"<ButtonPress-{b}>", self._on_press)
            sc.bind(f"<B{b}-Motion>", self._on_drag)
            sc.bind(f"<ButtonRelease-{b}>", self._on_release)
        sc.bind("<Double-Button-1>", lambda e: self.fit())
        sc.bind("<Enter>", lambda e: sc.focus_set())
        for seq, fn in (("<Control-plus>", lambda e: self.step_zoom(+1)),
                        ("<Control-equal>", lambda e: self.step_zoom(+1)),
                        ("<Control-KP_Add>", lambda e: self.step_zoom(+1)),
                        ("<Control-minus>", lambda e: self.step_zoom(-1)),
                        ("<Control-KP_Subtract>", lambda e: self.step_zoom(-1)),
                        ("<Control-Key-0>", lambda e: self.fit()),
                        ("<Control-Key-1>", lambda e: self.set_zoom(1.0)),
                        ("<Left>", lambda e: self._scroll_x(-1)),
                        ("<Right>", lambda e: self._scroll_x(+1)),
                        ("<Up>", lambda e: self._scroll_y(-1)),
                        ("<Down>", lambda e: self._scroll_y(+1))):
            sc.bind(seq, fn)
        sc.bind("<Configure>", self._on_resize)

    # ------------------------------------------------------------ geometry
    def _ppi(self):
        try:
            v = float(self.sc.winfo_fpixels("1i"))
            return v if v > 10 else 96.0
        except Exception:
            return 96.0

    def _zoom_limits(self):
        ppi = self._ppi()
        side = self.MAX_SIDE_PX / (max(self.w_in, self.h_in) * ppi)
        area = (self.MAX_AREA_PX / (self.w_in * self.h_in)) ** 0.5 / ppi
        return self.MIN_ZOOM, max(self.MIN_ZOOM, min(self.MAX_ZOOM, side, area))

    def _clamp(self, z):
        lo, hi = self._zoom_limits()
        return max(lo, min(hi, float(z)))

    def _viewport(self):
        return max(1, self.sc.winfo_width()), max(1, self.sc.winfo_height())

    def _fit_zoom(self):
        vw, vh = self._viewport()
        ppi = self._ppi()
        m = 2 * self.MARGIN
        z = min((vw - m) / (self.w_in * ppi), (vh - m) / (self.h_in * ppi))
        return self._clamp(z)

    # ------------------------------------------------------------ rendering
    def _render_photo(self, zoom):
        """Draw the figure off-screen at this zoom and return a PhotoImage."""
        from PIL import Image, ImageTk
        fig = self.fig
        dpi = self._ppi() * zoom
        old_dpi = fig.get_dpi()
        try:
            fig.set_dpi(dpi)
            fig.set_size_inches(self.w_in, self.h_in, forward=False)
            self.canvas.draw()
            arr = np.asarray(self.canvas.buffer_rgba())
            img = Image.fromarray(arr, "RGBA").convert("RGB")
        finally:
            fig.set_dpi(old_dpi)
            fig.set_size_inches(self.w_in, self.h_in, forward=False)
        return ImageTk.PhotoImage(img, master=self.sc)

    def _apply(self, anchor=None):
        """Show the page at self.zoom. anchor=(x, y) in viewport pixels keeps
        the point of the graph under the cursor in place while zooming."""
        sc = self.sc
        if anchor is not None:
            ax_, ay_ = anchor
            ox, oy = self._origin
            fx = (sc.canvasx(ax_) - ox) / self._scale      # inches on the page
            fy = (sc.canvasy(ay_) - oy) / self._scale
        if self._photo is None or self._photo_zoom != self.zoom:
            try:
                self._photo = self._render_photo(self.zoom)
                self._photo_zoom = self.zoom
            except Exception:
                traceback.print_exc()
                return
        pw, ph = self._photo.width(), self._photo.height()
        vw, vh = self._viewport()
        rw, rh = max(vw, pw + 2 * self.MARGIN), max(vh, ph + 2 * self.MARGIN)
        ox, oy = (rw - pw) // 2, (rh - ph) // 2
        sc.itemconfigure(self._img, image=self._photo)
        sc.coords(self._img, ox, oy)
        sc.coords(self._paper, ox - 1, oy - 1, ox + pw, oy + ph)
        sc.coords(self._shadow, ox + 3, oy + 3, ox + pw + 4, oy + ph + 4)
        sc.configure(scrollregion=(0, 0, rw, rh))
        self._origin = (ox, oy)
        self._last_vp = (vw, vh)
        self._scale = self._ppi() * self.zoom
        if anchor is not None:
            sc.xview_moveto(max(0.0, (ox + fx * self._scale - ax_) / rw))
            sc.yview_moveto(max(0.0, (oy + fy * self._scale - ay_) / rh))
        elif self.mode == "fit":
            sc.xview_moveto(0.0)
            sc.yview_moveto(0.0)
        self._update_zoom_label()

    def _update_zoom_label(self):
        pct = f"{self.zoom * 100:.0f}%"
        self._zoom_var.set(f"Fit ({pct})" if self.mode == "fit" else pct)

    def _schedule(self, anchor=None, delay=35):
        """Coalesce fast wheel notches into one re-render."""
        if anchor is not None:
            self._anchor = anchor
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
        def run():
            self._job = None
            a, self._anchor = self._anchor, None
            self._apply(a)
        self._job = self.after(delay, run)

    # ------------------------------------------------------------ zoom API
    def fit(self):
        self.mode = "fit"
        self.zoom = self._fit_zoom()
        self._apply()

    def set_zoom(self, z, anchor=None):
        self.mode = "manual"
        self.zoom = self._clamp(z)
        self._apply(anchor)

    def step_zoom(self, direction):
        steps = [0.25, 0.33, 0.50, 0.67, 0.75, 1.0, 1.25, 1.5, 2.0,
                 3.0, 4.0, 6.0, 8.0]
        z = self.zoom
        if direction > 0:
            nxt = [s for s in steps if s > z * 1.01]
            z = nxt[0] if nxt else steps[-1]
        else:
            prv = [s for s in steps if s < z * 0.99]
            z = prv[-1] if prv else steps[0]
        vw, vh = self._viewport()
        self.set_zoom(z, anchor=(vw / 2, vh / 2))

    # ------------------------------------------------------------ events
    def _on_zoom_box(self, _e=None):
        s = self._zoom_var.get().strip().lower()
        if s.startswith("fit"):
            self.fit()
            return "break"
        try:
            val = float(s.replace("%", "").strip())
        except ValueError:
            self._update_zoom_label()
            return "break"
        vw, vh = self._viewport()
        self.set_zoom(val / 100.0, anchor=(vw / 2, vh / 2))
        self.sc.focus_set()
        return "break"

    def _on_wheel(self, e, linux_dir=None):
        d = linux_dir if linux_dir is not None else (1 if e.delta > 0 else -1)
        if linux_dir is None and (e.state & 0x0001):     # Shift: sideways
            self._scroll_x(-d)
            return "break"
        self.mode = "manual"
        self.zoom = self._clamp(self.zoom * (self.WHEEL_STEP ** d))
        self._update_zoom_label()
        self._schedule(anchor=(e.x, e.y))
        return "break"

    def _scroll_x(self, d):
        self.sc.xview_scroll(int(d * 40), "units")
        return "break"

    def _scroll_y(self, d):
        self.sc.yview_scroll(int(d * 40), "units")
        return "break"

    def _on_press(self, e):
        self.sc.focus_set()
        self.sc.scan_mark(e.x, e.y)
        self.sc.configure(cursor="fleur")

    def _on_drag(self, e):
        self.sc.scan_dragto(e.x, e.y, gain=1)

    def _on_release(self, _e):
        self.sc.configure(cursor="")

    def _on_resize(self, _e=None):
        if self._resize_job is not None:
            try:
                self.after_cancel(self._resize_job)
            except Exception:
                pass
        def run():
            self._resize_job = None
            vp = self._viewport()
            # Switching tabs fires <Configure> without a real size change;
            # re-rendering the figure then is wasted work, so skip it.
            if self._photo is not None and vp == getattr(self, "_last_vp", None):
                return
            if vp[0] < 20 or vp[1] < 20:
                return               # hidden tab: render when it is shown
            if self.mode == "fit":
                self.fit()
            else:
                self._apply()
        self._resize_job = self.after(50, run)

    # ------------------------------------------------------------ export
    def save(self):
        from tkinter import filedialog, messagebox
        from matplotlib.transforms import Bbox
        path = filedialog.asksaveasfilename(
            parent=self, title="Save graph", defaultextension=".png",
            filetypes=[("PNG image (300 dpi)", "*.png"),
                       ("TIFF image (300 dpi)", "*.tif *.tiff"),
                       ("PDF", "*.pdf"), ("SVG", "*.svg"), ("EPS", "*.eps"),
                       ("JPEG image (300 dpi)", "*.jpg *.jpeg")])
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        kw = {"dpi": 300, "facecolor": "white"}
        if getattr(self.fig, "_prism_fixed", False):
            # exact page, same as on screen
            kw["bbox_inches"] = Bbox.from_bounds(0, 0, self.w_in, self.h_in)
        else:
            kw["bbox_inches"] = "tight"
            kw["pad_inches"] = 0.04
        if ext in (".tif", ".tiff"):
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        try:
            self.fig.savefig(path, **kw)
        except Exception as ex:
            messagebox.showerror("Save graph", f"Could not save the graph:\n{ex}", parent=self)
        finally:
            self.fig.set_size_inches(self.w_in, self.h_in, forward=False)

    # kept for older callers
    def _save(self):
        self.save()


class ResultsPanel(ttk.Frame):
    """Right-hand notebook that embeds tables and matplotlib figures."""

    def __init__(self, master, show_header=True, welcome=None):
        super().__init__(master, padding=(6, 6))
        self._welcome_text = welcome or "Run an analysis \u2014 tables and figures appear here as tabs."
        if show_header:
            header = ttk.Frame(self)
            header.pack(fill="x")
            ttk.Label(header, text="Results",
                      font=("TkDefaultFont", 11, "bold")).pack(side="left")
            ttk.Button(header, text="Clear all", command=self.clear
                       ).pack(side="right")
            ttk.Button(header, text="Close current", command=self.close_current
                       ).pack(side="right", padx=(0, 6))
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, pady=(6, 0))
        self._empty = None
        self._show_welcome()
        self._fig_counter = 0
        # Hook fired whenever a new result tab is added — used to raise
        # the outer Spreadsheet/Results notebook to the Results pane.
        self.on_activity = None


    def _show_welcome(self):
        self._empty = ttk.Label(
            self.nb,
            text=self._welcome_text,
            padding=24, anchor="center", justify="center",
        )
        self.nb.add(self._empty, text="Welcome")

    def _drop_welcome(self):
        if self._empty is not None:
            try:
                self.nb.forget(self._empty)
            except Exception:
                pass
            self._empty = None

    def clear(self):
        # Remember how the user was looking at the plot (zoom + scroll) so a
        # live re-draw keeps the same view instead of jumping back to Fit.
        self._kept_view = None
        for t in list(self.nb.tabs()):
            try:
                w = self.nb.nametowidget(t)
            except Exception:
                w = None
            if self._kept_view is None and isinstance(w, FigurePageView):
                try:
                    self._kept_view = {"mode": w.mode, "zoom": w.zoom,
                                       "x": w.sc.xview()[0], "y": w.sc.yview()[0]}
                except Exception:
                    self._kept_view = None
            self.nb.forget(t)
            if w is not None and w is not self._empty:
                fig = getattr(w, "_fig", None)
                try:
                    w.destroy()
                except Exception:
                    pass
                if fig is not None:
                    try:
                        plt.close(fig)
                    except Exception:
                        pass
        self._fig_counter = 0
        self._show_welcome()

    def close_current(self):
        cur = self.nb.select()
        if cur:
            self.nb.forget(cur)
            if not self.nb.tabs():
                self._show_welcome()

    def _add_tab(self, widget, title):
        self._drop_welcome()
        short = title if len(title) <= 38 else title[:35] + "…"
        self.nb.add(widget, text=short)
        self.nb.select(widget)
        try:
            if callable(self.on_activity):
                self.on_activity()
        except Exception:
            pass


    def add_dataframe(self, df, title):
        frame = ttk.Frame(self.nb)
        cols = [str(c) for c in df.columns]
        tv = ttk.Treeview(frame, columns=cols, show="headings", height=20)
        for c in cols:
            tv.heading(c, text=c)
            try:
                sample = df[c].astype(str).head(20).tolist()
            except Exception:
                sample = [""]
            w = max(80, min(280, 9 * max([len(c)] + [len(s) for s in sample])))
            tv.column(c, width=w, anchor="w", stretch=True)
        for _, row in df.iterrows():
            tv.insert("", "end", values=[_fmt_cell(v) for v in row.tolist()])
        vsb = ttk.Scrollbar(frame, orient="vertical", command=tv.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=tv.xview)
        tv.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        tv.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="we")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self._add_tab(frame, title)

    def add_rows(self, rows, title):
        if not rows:
            self.add_text("(no rows)", title); return
        self.add_dataframe(pd.DataFrame(rows), title)

    def add_text(self, text, title):
        frame = ttk.Frame(self.nb)
        txt = tk.Text(frame, wrap="word", height=20)
        txt.insert("1.0", text)
        txt.configure(state="disabled")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=vsb.set)
        txt.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self._add_tab(frame, title)

    def _fallback_fig_title(self):
        fn = getattr(self, "fig_title_fn", None)
        if fn is not None:
            try:
                t = fn()
                if t:
                    return t
            except Exception:
                pass
        return f"Figure {self._fig_counter}"

    def add_figure(self, fig, title=None):
        self._fig_counter += 1
        if not title:
            try:
                title = (fig._suptitle.get_text() if fig._suptitle else "") \
                        or (fig.axes[0].get_title() if fig.axes else "") \
                        or self._fallback_fig_title()
            except Exception:
                title = self._fallback_fig_title()
        # Polish to Prism/GraphPad-style look before drawing
        try:
            _prettify_figure(fig)
        except Exception:
            pass
        # Figures that were not laid out with fixed Prism geometry get one
        # tight layout pass; after that the page size never changes again.
        if not getattr(fig, "_prism_fixed", False):
            try:
                fig.tight_layout(pad=0.5)
            except Exception:
                pass
            try:
                fig.set_layout_engine("none")
            except Exception:
                pass
        # GraphPad-style page view: zoom magnifies the whole page around the
        # cursor, drag moves it, double-click fits. Axis ranges never change.
        view = FigurePageView(self.nb, fig)
        view._fig = fig
        view._canvas = view.canvas
        view._toolbar = None
        self._add_tab(view, title)
        kept = getattr(self, "_kept_view", None)
        self._kept_view = None
        # first fit happens once the tab has its real size
        def _first_view():
            view.fit()
            if kept and kept.get("mode") == "manual":
                try:
                    view.set_zoom(kept["zoom"])
                    view.update_idletasks()
                    view.sc.xview_moveto(kept["x"])
                    view.sc.yview_moveto(kept["y"])
                except Exception:
                    traceback.print_exc()
        view.after_idle(_first_view)


class _ResultsRouter:
    """Figures go to the Plot tab, tables and text to the Results tab."""

    def __init__(self, plots, tables):
        self.plots, self.tables = plots, tables
        self.on_activity = None

    def add_figure(self, fig, title=None):
        self.plots.add_figure(fig, title)

    def add_dataframe(self, df, title):
        self.tables.add_dataframe(df, title)

    def add_rows(self, rows, title):
        self.tables.add_rows(rows, title)

    def add_text(self, text, title):
        self.tables.add_text(text, title)

    def clear(self):
        self.plots.clear()
        self.tables.clear()


class _Tee:
    def __init__(self, *streams):
        self.streams = [x for x in streams if x is not None]

    def write(self, data):
        for st in self.streams:
            try:
                st.write(data)
            except Exception:
                pass
        return len(data)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def _embed_pending_figures():
    """Capture all currently-open matplotlib figures into the results panel."""
    if _RESULTS_PANEL is None:
        return False
    nums = plt.get_fignums()
    if not nums:
        return True
    for n in nums:
        fig = plt.figure(n)
        _RESULTS_PANEL.add_figure(fig)
    for n in list(plt.get_fignums()):
        try:
            plt._pylab_helpers.Gcf.destroy(n)
        except Exception:
            pass
    return True


# Monkey-patch plt.show so any plt.show() call lands in the results panel
# when the integrated GUI is active. Falls back to the normal window when not.
_ORIG_PLT_SHOW = plt.show
def _plt_show_integrated(*args, **kwargs):
    if _RESULTS_PANEL is None:
        return _ORIG_PLT_SHOW(*args, **kwargs)
    _embed_pending_figures()
plt.show = _plt_show_integrated

# ---------------------------------------------------------------------

def _read_any_table(path: str, sheet: Optional[str] = None) -> pd.DataFrame: 
    if not isinstance(path, str) or not path.strip(): 
        raise ValueError("No file path provided.") 
    if not os.path.exists(path): 
        raise FileNotFoundError(f"File not found: {path}") 
    if not os.path.isfile(path): 
        raise ValueError(f"Selected path is not a file: {path}") 
    if not os.access(path, os.R_OK): 
        raise PermissionError(f"Insufficient read permission for: {path}") 
    ext = os.path.splitext(path)[1].lower() 
    try: 
        if ext in {".xlsx", ".xlsm", ".xltx", ".xltm"}: 
            return pd.read_excel(path, sheet_name=(sheet or 0), engine="openpyxl") 
        elif ext == ".xls": 
            try: 
                return pd.read_excel(path, sheet_name=(sheet or 0), engine="xlrd") 
            except Exception: 
                raise ValueError("Reading .xls requires 'xlrd'. Install xlrd or save as .xlsx and try again.") 
        else: 
            return pd.read_csv(path) 
    except PermissionError as pe: 
        raise PermissionError( 
            f"Permission denied for '{path}'. " 
            "Close the file in Excel, ensure it’s not read-only or blocked, " 
            "and copy it to a local folder you own (e.g., Documents) before retrying." 
        ) from pe 
    except OSError as oe: 
        if getattr(oe, 'errno', None) == 13: 
            raise PermissionError( 
                f"OS blocked access to '{path}' (errno 13). " 
                "Close any app using the file and retry, or move the file to a local, writable folder." 
            ) from oe 
        raise 
def _excel_sheet_names(path: str) -> List[str]: 
    ext = os.path.splitext(path)[1].lower() 
    if ext not in {".xlsx", ".xlsm", ".xltx", ".xltm", ".xls"}: 
        return [] 
    try: 
        xls = pd.ExcelFile(path, engine=("openpyxl" if ext != ".xls" else "xlrd")) 
        return list(xls.sheet_names) 
    except Exception as e: 
        print(f"(Excel) Could not read sheet names: {e}") 
        return [] 
def _pick_excel_sheet_dialog(path: str) -> Optional[str]: 
    sheets = _excel_sheet_names(path) 
    if not sheets: 
        return None 
    default = "data" if "data" in {s.lower() for s in sheets} else sheets[0] 
    dlg = tk.Toplevel() 
    dlg.title("Choose Excel sheet") 
    dlg.resizable(False, False) 
    ttk.Label(dlg, text="Select sheet to import:").pack(padx=12, pady=(12, 4)) 
    var = tk.StringVar(value=default) 
    cb = ttk.Combobox(dlg, textvariable=var, values=sheets, state="readonly", width=28) 
    cb.pack(padx=12, pady=(0, 8)) 
    chosen = {"name": None} 
    def _ok(): 
        chosen["name"] = var.get().strip() or None 
        dlg.destroy() 
    def _cancel(): 
        chosen["name"] = None 
        dlg.destroy() 
    btns = ttk.Frame(dlg); btns.pack(padx=12, pady=(0, 10)) 
    ttk.Button(btns, text="OK", command=_ok).grid(row=0, column=0, padx=6) 
    ttk.Button(btns, text="Cancel", command=_cancel).grid(row=0, column=1, padx=6) 
    dlg.grab_set() 
    dlg.wait_window() 
    return chosen["name"] 
# ---------------------------------------------------------------------
# Wide-form Excel loader 
def is_wide_excel(path: str, sheet: Optional[str] = None) -> bool: 
    try: 
        df_raw = pd.read_excel(path, header=None, nrows=2, engine="openpyxl", sheet_name=(sheet or 0)) 
        if df_raw.shape[0] < 2: 
            return False 
        first_row = df_raw.iloc[0].tolist() 
        second_row = df_raw.iloc[1].tolist() 
        cond1 = all(isinstance(x, str) for x in first_row if pd.notna(x)) 
        cond2 = any(isinstance(y, (int, float)) for y in second_row if pd.notna(y)) 
        return cond1 and cond2 
    except Exception: 
        return False 
def load_excel_wide(path: str, sheet: Optional[str] = None) -> Tuple[Dict[str, List[float]], pd.DataFrame]: 
    df_raw = pd.read_excel(path, header=None, engine="openpyxl", sheet_name=(sheet or 0)) 
    if df_raw.shape[0] < 2 or df_raw.shape[1] < 1: 
        raise ValueError("Wide-format Excel must have at least 1 column and 2 rows (names + values).") 
    group_names = [str(x).strip() for x in df_raw.iloc[0].tolist()] 
    df_values = df_raw.iloc[1:].reset_index(drop=True) 
    long_rows = [] 
    for col_idx, group in enumerate(group_names): 
        if group is None or group == "" or str(group).lower() == "nan": 
            group = f"Group_{col_idx+1}" 
        series = pd.to_numeric(df_values.iloc[:, col_idx], errors="coerce").dropna() 
        for val in series.tolist(): 
            long_rows.append({"group": group, "value": float(val)}) 
    df_long = pd.DataFrame(long_rows, columns=["group", "value"]) 
    data_dict = {grp: sub["value"].tolist() for grp, sub in df_long.groupby("group")} 
    if not data_dict: 
        raise ValueError("No numeric values found when interpreting columns as groups.") 
    return data_dict, df_long 
# ---------------------------------------------------------------------
# loader 
def load_data(file_path: Optional[str], sheet: Optional[str] = None) -> Tuple[Dict[str, List[float]], pd.DataFrame]: 
    if not file_path: 
        raise ValueError("Please select a data file (CSV or Excel).") 
    df_raw = _read_any_table(file_path, sheet=sheet) 
    if df_raw.shape[1] < 2: 
        raise ValueError("Table must have at least two columns: group, value (optional third: subject).") 
    cols_lower = {c.lower(): c for c in df_raw.columns} 
    group_col = cols_lower.get("group", df_raw.columns[0]) 
    value_col = cols_lower.get("value", df_raw.columns[1]) 
    subject_col = cols_lower.get("subject", None) 
    df = df_raw.copy() 
    df.rename(columns={group_col: "group", value_col: "value"}, inplace=True) 
    if subject_col: 
        df.rename(columns={subject_col: "subject"}, inplace=True) 
    df = df.dropna(subset=["group", "value"]).copy() 
    df["value"] = pd.to_numeric(df["value"], errors="coerce") 
    df = df.dropna(subset=["value"]).copy() 
    data_dict: Dict[str, List[float]] = {} 
    for grp, sub in df.groupby("group"): 
        vals = pd.to_numeric(sub["value"], errors="coerce").dropna().astype(float).tolist() 
        if len(vals) > 0: 
            data_dict[str(grp)] = vals 
    if len(data_dict) < 1: 
        raise ValueError("No valid groups with data found in the table.") 
    return data_dict, df 
# ---------------------------------------------------------------------
# Color helpers
# NEW: Edge color + hatch (pattern) support
EDGE_COLORS = {}  # e.g., {"Group1": "black", "Group2": None}
HATCHES = {}      # e.g., {"Group1": "//", "Group2": "xx", "Group3": ""}
ERROR_COLORS = {}  # per-group error bar color
POINT_COLORS = {}  # per-group point/marker color

# Rotating infill patterns auto-assigned per category (in addition to color).
HATCH_PALETTE = ["//", "xx", "..", "++", "\\\\", "oo", "**", "||", "--", "OO"]

def clean_hatch(h):
    # Return the hatch string as-is. Stripping backslashes silently turned
    # "\\" patterns into "no infill", so we only normalize non-strings.
    if not isinstance(h, str):
        return ""
    return h

def ensure_hatches_for_keys(keys, hatches=None):
    """Auto-assign a unique infill pattern to each category, preserving any
    user-specified entries. Also updates the global HATCHES dict so bar
    plots pick up patterns automatically."""
    out = dict(hatches or {})
    for i, k in enumerate(keys):
        # Only auto-assign when the key is missing entirely. An explicit ""
        # means the user chose "(none)" / solid and must be preserved.
        if k not in out:
            out[k] = HATCH_PALETTE[i % len(HATCH_PALETTE)]
    HATCHES.update(out)
    return out

 
def tuple_to_hex(rgb) -> str: 
    r, g, b = [int(255*x) for x in rgb[:3]] 
    return f"#{r:02X}{g:02X}{b:02X}" 
def assign_colors(categories: List[str], base_colors: Dict[str, str]) -> Dict[str, str]: 
    pal = active_palette()
    return {cat: base_colors.get(cat, pal[i % len(pal)]) for i, cat in enumerate(categories)} 
def ensure_colors_for_keys(keys: List[str], colors: Dict[str, str]) -> Dict[str, str]: 
    out = {k: v for k, v in (colors or {}).items() 
           if k in keys and isinstance(v, str) and v.startswith("#") and len(v) in (4,7)} 
    needed = [c for c in keys if c not in out] 
    if needed: 
        auto = assign_colors(keys, {}) 
        for c in needed: 
            out[c] = auto.get(c, "#777777") 
    return out 
# ---------------------------------------------------------------------
# Stats, formatting, tables, plots 
def adjust_pvals(pvals: List[float], method: str = "holm") -> np.ndarray: 
    pvals = np.asarray(pvals, dtype=float) 
    if method is None or str(method).strip().lower() == 'none': 
        return pvals 
    m = len(pvals) 
    if m == 0: 
        return pvals 
    method = method.lower().strip() 
    if method == "bonferroni": 
        return np.clip(pvals * m, 0, 1) 
    elif method == "holm": 
        order = np.argsort(pvals) 
        adjusted = np.empty(m, dtype=float) 
        running_max = 0.0 
        for i, idx in enumerate(order): 
            adj = min(pvals[idx] * (m - i), 1.0) 
            running_max = max(running_max, adj) 
            adjusted[idx] = running_max 
        return adjusted 
    elif method in {"bh","fdr","benjamini-hochberg"}: 
        order = np.argsort(pvals) 
        ranked = pvals[order] 
        denom = np.arange(1, m+1) 
        q = ranked * m / denom 
        q = np.minimum.accumulate(q[::-1])[::-1] 
        adjusted = np.empty_like(pvals) 
        adjusted[order] = np.clip(q, 0, 1) 
        return adjusted 
    return pvals 
def diagnostics(data: Dict[str, List[float]]) -> Tuple[Dict[str, Tuple[Optional[float], Optional[float]]], Tuple[Optional[float], Optional[float]]]: 
    cats = list(data.keys()) 
    arrays = [np.asarray(data[c], dtype=float) for c in cats] 
    print("\n=== Diagnostics ===") 
    shapiro = {} 
    for c, arr in zip(cats, arrays): 
        if len(arr) >= 3: 
            try: 
                w, p = stats.shapiro(arr) 
                print(f" Shapiro–Wilk ({c}): W={w:.3f}, p={p:.3e}") 
                shapiro[c] = (float(w), float(p)) 
            except Exception as e: 
                print(f" Shapiro–Wilk ({c}): error ({e})") 
                shapiro[c] = (None, None) 
        else: 
            print(f" Shapiro–Wilk ({c}): n={len(arr)} (<3), skipped.") 
            shapiro[c] = (None, None) 
    if all(len(a) >= 2 for a in arrays) and len(arrays) >= 2: 
        try: 
            w, p = stats.levene(*arrays, center='median') 
            print(f" Levene (equal variances across groups): W={w:.3f}, p={p:.3e}") 
            levene = (float(w), float(p)) 
        except Exception as e: 
            print(f" Levene: error ({e})") 
            levene = (None, None) 
    else: 
        print(" Levene: not enough data across groups.") 
        levene = (None, None) 
    return shapiro, levene 
def format_p_label(p: float) -> str: 
    # GraphPad style: exact P to four decimals, floor at P<0.0001
    if p < 0.0001: return "P<0.0001" 
    if p >= 0.9999: return "P>0.9999" 
    return f"P={p:.4f}" 
def format_sig_marker(p: float, mode: str = "p-value") -> str: 
    try: 
        p = float(p) 
    except Exception: 
        return "" if mode == "asterisks" else "p=NA" 
    if mode == "asterisks": 
        if p < 0.0001: return "****" 
        if p < 0.001: return "***" 
        if p < 0.01: return "**" 
        if p < 0.05: return "*" 
        return "ns" 
    return format_p_label(p) 
def compute_descriptives(data: Dict[str, List[float]], ci_level: float = 0.95) -> pd.DataFrame: 
    rows = [] 
    alpha = 1.0 - float(ci_level) 
    for g, vals in data.items(): 
        x = np.asarray(vals, dtype=float) 
        x = x[~np.isnan(x)] 
        n = int(x.size) 
        if n == 0: 
            rows.append({"group": g, "n": 0, "mean": np.nan, "sd": np.nan, "se": np.nan, 
                         "ci_low": np.nan, "ci_high": np.nan, "ci_level": ci_level}) 
            continue 
        mean = float(np.mean(x)) 
        sd = float(np.std(x, ddof=1)) if n > 1 else 0.0 
        se = (sd / np.sqrt(n)) if n > 0 else np.nan 
        if n > 1 and np.isfinite(se): 
            tcrit = stats.t.ppf(1 - alpha / 2.0, df=n - 1) 
            half = float(tcrit * se) 
            ci_low = mean - half 
            ci_high = mean + half 
        else: 
            ci_low = np.nan 
            ci_high = np.nan 
        rows.append({ 
            "group": g, "n": n, "mean": mean, "sd": sd, "se": se, 
            "ci_low": ci_low, "ci_high": ci_high, "ci_level": ci_level 
        }) 
    df_desc = pd.DataFrame(rows, columns=["group","n","mean","sd","se","ci_low","ci_high","ci_level"]) 
    return df_desc 
# Y-label history 
HISTORY_FILE = "y_label_history.json" 
HISTORY_LIMIT = 4 
def load_y_label_history() -> List[str]: 
    try: 
        if os.path.exists(HISTORY_FILE): 
            with open(HISTORY_FILE, "r", encoding="utf-8") as f: 
                data = json.load(f) 
                if isinstance(data, list): 
                    return [str(x) for x in data][:HISTORY_LIMIT] 
    except Exception: 
        pass 
    return [] 
def save_y_label_to_history(label: str): 
    if not label or not isinstance(label, str): 
        return 
    label = label.strip() 
    if not label: 
        return 
    hist = load_y_label_history() 
    hist = [h for h in hist if h.strip().lower() != label.lower()] 
    hist.insert(0, label) 
    hist = hist[:HISTORY_LIMIT] 
    try: 
        with open(HISTORY_FILE, "w", encoding="utf-8") as f: 
            json.dump(hist, f, ensure_ascii=False, indent=2) 
    except Exception: 
        pass 
# Q–Q plots and tables 
def qq_plot_groups(data: Dict[str, List[float]], title: str = "Q–Q plots (Normality check)"): 
    cats = [g for g in data.keys() if len(data[g]) >= 3] 
    if not cats: 
        print("\n(Q–Q plots) Not enough data (need ≥3 per group).") 
        return 
    n = len(cats) 
    cols = min(4, n) 
    rows = int(np.ceil(n / cols)) 
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.4, rows*3.2), squeeze=False) 
    for idx, g in enumerate(cats): 
        r = idx // cols 
        c = idx % cols 
        ax = axes[r][c] 
        x = np.asarray(data[g], dtype=float) 
        stats.probplot(x, dist="norm", plot=ax) 
        ax.set_title(f"{g} (n={len(x)})", fontsize=9) 
    for idx in range(n, rows*cols): 
        r = idx // cols 
        c = idx % cols 
        axes[r][c].set_visible(False) 
    fig.suptitle(title, fontsize=11) 
    fig.tight_layout(rect=[0, 0, 1, 0.96]) 
def _make_table_figure(df, title: str, max_height_in=16.0): 
    if isinstance(df, pd.DataFrame): 
        data = df.copy() 
    else: 
        raise ValueError("Input must be a pandas DataFrame") 
    rows, cols = data.shape 
    fig_w = max(6.0, 1.2 * max(1, cols)) 
    fig_h = min(max(2.4, 0.6 + 0.36 * max(1, rows)), max_height_in) 
    fig, ax = plt.subplots(figsize=(fig_w, fig_h)) 
    # Add scroll-wheel zoom for y-axis (except Pie chart) 
    def on_scroll(event): 
        if event.inaxes != ax: 
            return 
        cur_ylim = ax.get_ylim() 
        y_min, y_max = cur_ylim 
        range_y = (y_max - y_min) 
        base_scale = 1.1 
        if event.button == 'up': 
            scale_factor = 1 / base_scale 
        elif event.button == 'down': 
            scale_factor = base_scale 
        else: 
            scale_factor = 1 
        new_range = range_y * scale_factor 
        center = event.ydata if event.ydata is not None else (y_min + y_max) / 2 
        new_ymin = center - new_range / 2 
        new_ymax = center + new_range / 2 
        ax.set_ylim(new_ymin, new_ymax) 
        ax.figure.canvas.draw_idle() 
    fig.canvas.mpl_connect('scroll_event', on_scroll) 
    ax.axis("off") 
    ax.set_title(title, fontsize=12, pad=8) 
    str_vals = [[str(v) for v in row] for row in data.values] 
    table = ax.table(cellText=str_vals, 
                     colLabels=[str(c) for c in data.columns], 
                     loc="upper left", 
                     cellLoc="center") 
    table.auto_set_font_size(False) 
    base_fs = 10 
    density = (rows * cols) / 120.0 
    fs = max(6, int(round(base_fs - 2 * density))) 
    table.set_fontsize(fs) 
    table.scale(1.0, 1.1) 
    plt.tight_layout() 
    return fig 
# ---------------------------------------------------------------------
# NEW: builder for the "long table" (export + viewer reuse) 
def build_pairwise_long_table(pairwise_results) -> pd.DataFrame: 
    """ 
    Build the formatted 'long' table for pairwise results, reusing the same 
    formatting shown in the popup (stat to 3dp, p values in 3e/≤0.1 style). 
    """ 
    if not pairwise_results: 
        return pd.DataFrame(columns=["ref", "group", "name", "stat", "p_raw", "p_adj"]) 
    df = pd.DataFrame(pairwise_results).copy() 
    for c in ["ref", "group", "name", "stat", "p_raw", "p_adj"]: 
        if c not in df.columns: 
            df[c] = np.nan 
    def _fmt_stat(x): 
        return "" if pd.isna(x) else f"{x:.3f}" 
    def _fmt_p(x): 
        if pd.isna(x): 
            return "" 
        try: 
            x = float(x) 
        except Exception: 
            return str(x) 
        if 0.001 <= x < 0.1: 
            s = f"{x:.6f}".rstrip("0").rstrip(".") 
        else: 
            s = f"{x:.3e}" 
        return s 
    df_long = df[["ref", "group", "name", "stat", "p_raw", "p_adj"]].copy() 
    df_long["stat"] = df_long["stat"].map(_fmt_stat) 
    df_long["p_raw"] = df_long["p_raw"].map(_fmt_p) 
    df_long["p_adj"] = df_long["p_adj"].map(_fmt_p) 
    df_long = df_long.sort_values(["ref", "group", "name"], kind="stable") 
    return df_long 
# ---------------------------------------------------------------------
# NEW: scrollable popup for the significance (pairwise) long table 
def show_pairwise_long_table_popup(df_long: pd.DataFrame, title: str = "Pairwise comparisons — p-values (long table)"): 
    if _RESULTS_PANEL is not None:
        _RESULTS_PANEL.add_dataframe(df_long, title)
        return
    win = tk.Toplevel()
    win.title(title)
    win.geometry("1100x600")
    frame = ttk.Frame(win, padding=(8, 8))
    frame.pack(fill="both", expand=True)
    cols = [str(c) for c in df_long.columns]
    tv = ttk.Treeview(frame, columns=cols, show="headings", height=20)
    for c in cols:
        tv.heading(c, text=c)
        tv.column(c, width=140, anchor="w", stretch=True)
    for _, row in df_long.iterrows():
        tv.insert("", "end", values=[_fmt_cell(v) for v in row.tolist()])
    vsb = ttk.Scrollbar(frame, orient="vertical", command=tv.yview)
    tv.configure(yscrollcommand=vsb.set)
    tv.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")

def show_pairwise_long_table_figure(pairwise_results): 
    if not pairwise_results: 
        print("\n(No pairwise comparisons to display)") 
        return 
    df_long = build_pairwise_long_table(pairwise_results) 
    # Thresholds for switching to the scrollable popup 
    ROW_THRESHOLD = 2 
    COL_THRESHOLD = 8 
    if len(df_long) > ROW_THRESHOLD or df_long.shape[1] > COL_THRESHOLD: 
        show_pairwise_long_table_popup(df_long, title="Pairwise comparisons — p-values (long table)") 
        return 
    # For smaller tables, keep the figure but improve readability 
    fig = _make_table_figure( 
        df_long, 
        title="Pairwise comparisons — p-values (long table)", 
        max_height_in=22.0 
    ) 
    # Optionally bump font size and row height 
    for a in fig.axes: 
        for artist in a.get_children(): 
            if hasattr(artist, 'set_fontsize') and hasattr(artist, 'scale'): 
                try: 
                    artist.set_fontsize(10) # larger text 
                    artist.scale(1.0, 1.50) # taller rows 
                except Exception: 
                    pass 
    plt.tight_layout() 
def show_normality_table(rows: List[Dict[str, str]], title: str = "Normality tests"): 
    if _RESULTS_PANEL is not None:
        _RESULTS_PANEL.add_rows(rows, title)
        return
    win = tk.Toplevel()
    win.title(title)
    win.geometry("1100x600")
    frame = ttk.Frame(win, padding=(8, 8))
    frame.pack(fill="both", expand=True)
    df_n = pd.DataFrame(rows) if rows else pd.DataFrame()
    cols = [str(c) for c in df_n.columns] if not df_n.empty else ["info"]
    tv = ttk.Treeview(frame, columns=cols, show="headings", height=20)
    for c in cols:
        tv.heading(c, text=c)
        tv.column(c, width=140, anchor="w", stretch=True)
    if df_n.empty:
        tv.insert("", "end", values=("(no rows)",))
    else:
        for _, row in df_n.iterrows():
            tv.insert("", "end", values=[_fmt_cell(v) for v in row.tolist()])
    vsb = ttk.Scrollbar(frame, orient="vertical", command=tv.yview)
    tv.configure(yscrollcommand=vsb.set)
    tv.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")

def show_descriptives_table(df: pd.DataFrame, title: str = "Descriptives"): 
    if _RESULTS_PANEL is not None:
        _RESULTS_PANEL.add_dataframe(df, title)
        return
    win = tk.Toplevel()
    win.title(title)
    win.geometry("1100x600")
    frame = ttk.Frame(win, padding=(8, 8))
    frame.pack(fill="both", expand=True)
    cols = [str(c) for c in df.columns]
    tv = ttk.Treeview(frame, columns=cols, show="headings", height=20)
    for c in cols:
        tv.heading(c, text=c)
        tv.column(c, width=140, anchor="w", stretch=True)
    for _, row in df.iterrows():
        tv.insert("", "end", values=[_fmt_cell(v) for v in row.tolist()])
    vsb = ttk.Scrollbar(frame, orient="vertical", command=tv.yview)
    tv.configure(yscrollcommand=vsb.set)
    tv.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")

def run_normality_all(data: Dict[str, List[float]], alpha: float) -> Dict[str, Dict[str, dict]]: 
    results: Dict[str, Dict[str, dict]] = {} 
    for g, vals in data.items(): 
        x = np.asarray(vals, dtype=float) 
        n = len(x) 
        mu = np.mean(x) 
        sigma = np.std(x, ddof=1) if n > 1 else 0.0 
        group_res: Dict[str, dict] = {} 
        if n >= 3: 
            try: 
                stat, p = stats.shapiro(x) 
                group_res["Shapiro–Wilk"] = {"stat": float(stat), "p": float(p), "decision": (p >= alpha)} 
            except Exception as e: 
                group_res["Shapiro–Wilk"] = {"stat": None, "p": None, "decision": None, "error": str(e)} 
        else: 
            group_res["Shapiro–Wilk"] = {"stat": None, "p": None, "decision": None, "note": "n<3"} 
        if n >= 8: 
            try: 
                stat, p = stats.normaltest(x) 
                group_res["D’Agostino K²"] = {"stat": float(stat), "p": float(p), "decision": (p >= alpha)} 
            except Exception as e: 
                group_res["D’Agostino K²"] = {"stat": None, "p": None, "decision": None, "error": str(e)} 
        else: 
            group_res["D’Agostino K²"] = {"stat": None, "p": None, "decision": None, "note": "n<8"} 
        if n >= 2: 
            try: 
                stat, p = stats.jarque_bera(x) 
                group_res["Jarque–Bera"] = {"stat": float(stat), "p": float(p), "decision": (p >= alpha)} 
            except Exception as e: 
                group_res["Jarque–Bera"] = {"stat": None, "p": None, "decision": None, "error": str(e)} 
        else: 
            group_res["Jarque–Bera"] = {"stat": None, "p": None, "decision": None, "note": "n<2"} 
        try: 
            ad = stats.anderson(x, dist='norm') 
            levels = list(ad.significance_level) 
            crits = list(ad.critical_values) 
            level_to_crit = {float(l): float(c) for l, c in zip(levels, crits)} 
            stat = float(ad.statistic) 
            reject_5 = stat > level_to_crit.get(5.0, np.nan) 
            group_res["Anderson–Darling"] = { 
                "stat": stat, "p": None, "decision": (not reject_5), 
                "critical_values": level_to_crit, 
                "note": "Decision at 5% via critical values; no p-value." 
            } 
        except Exception as e: 
            group_res["Anderson–Darling"] = {"stat": None, "p": None, "decision": None, "error": str(e)} 
        if _HAS_LILLIEFORS and n >= 3: 
            try: 
                stat, p = lilliefors(x, dist='norm', pvalmethod='approx') 
                group_res["Lilliefors"] = {"stat": float(stat), "p": float(p), "decision": (p >= alpha)} 
            except Exception as e: 
                group_res["Lilliefors"] = {"stat": None, "p": None, "decision": None, "error": str(e)} 
        else: 
            if not _HAS_LILLIEFORS: 
                group_res["Lilliefors"] = {"stat": None, "p": None, "decision": None, "note": "statsmodels not installed"} 
        if n >= 3 and sigma > 0: 
            try: 
                stat, p = stats.kstest(x, 'norm', args=(mu, sigma)) 
                group_res["KS (param est)"] = { 
                    "stat": float(stat), "p": float(p), "decision": (p >= alpha), 
                    "note": "Params estimated; p conservative. Prefer Lilliefors if available." 
                } 
            except Exception as e: 
                group_res["KS (param est)"] = {"stat": None, "p": None, "decision": None, "error": str(e)} 
        else: 
            group_res["KS (param est)"] = {"stat": None, "p": None, "decision": None, "note": "n<3 or σ=0"} 
        results[g] = group_res 
    return results 
def flatten_normality_results(results: Dict[str, Dict[str, dict]]) -> List[Dict[str, str]]: 
    rows: List[Dict[str, str]] = [] 
    for g, tests in results.items(): 
        for test_name, res in tests.items(): 
            stat = res.get("stat") 
            pval = res.get("p") 
            dec = res.get("decision") 
            note = res.get("note") or res.get("error") 
            if test_name == "Anderson–Darling" and res.get("critical_values"): 
                note = (note or "") 
                crits = res["critical_values"] 
                note = f"{note} crit@5%={crits.get(5.0,'NA')}".strip() 
            rows.append({ 
                "Group": g, 
                "Test": test_name, 
                "Stat": "NA" if stat is None else f"{stat:.4f}", 
                "p-value": "NA" if pval is None else f"{pval:.4e}", 
                "Decision": "NA" if dec is None else ("pass" if dec else "reject"), 
                "Note": note or "" 
            }) 
    return rows 
def run_tukey_all_pairs(data: Dict[str, List[float]], alpha: float) -> List[Dict[str, float]]: 
    if not _HAS_TUKEY: raise ImportError("Tukey HSD needs 'statsmodels'.") 
    endog, groups = [], [] 
    for g, vals in data.items(): 
        endog.extend(vals); groups.extend([g] * len(vals)) 
    endog = np.asarray(endog, dtype=float) 
    groups = np.asarray(groups, dtype=object) 
    tukey = pairwise_tukeyhsd(endog=endog, groups=groups, alpha=alpha) 
    rows = tukey.summary().data[1:] 
    out = [] 
    for g1, g2, meandiff, p_adj, *_ in rows: 
        out.append({"ref": str(g1), "group": str(g2), "name": "Tukey HSD", 
                    "stat": float(meandiff), "p_raw": float(p_adj), "p_adj": float(p_adj)}) 
    return out 
def run_dunn_all_pairs(df: pd.DataFrame, correction: str) -> List[Dict[str, float]]: 
    if not _HAS_SCPH: raise ImportError("Dunn's needs 'scikit-posthocs'.") 
    corr_map = {"bonferroni":"bonferroni", "holm":"holm", "bh":"fdr_bh"} 
    p_adjust = corr_map.get(correction.lower().strip(), "holm") 
    dunn_df = sp.posthoc_dunn(df, val_col="value", group_col="group", p_adjust=p_adjust) 
    cats = list(dunn_df.columns) 
    out = [] 
    for i in range(len(cats)): 
        for j in range(i+1, len(cats)): 
            g1, g2 = cats[i], cats[j] 
            p_adj = float(dunn_df.loc[g1, g2]) 
            out.append({"ref": str(g1), "group": str(g2), "name": "Dunn's test", 
                        "stat": np.nan, "p_raw": p_adj, "p_adj": p_adj}) 
    return out 
def run_gameshowell_all_pairs(df: pd.DataFrame) -> List[Dict[str, float]]: 
    if not _HAS_SCPH: raise ImportError("Games–Howell needs 'scikit-posthocs'.") 
    gh = sp.posthoc_gameshowell(df, val_col='value', group_col='group') 
    cats = list(gh.columns) 
    out = [] 
    for i in range(len(cats)): 
        for j in range(i+1, len(cats)): 
            g1, g2 = cats[i], cats[j] 
            p_adj = float(gh.loc[g1, g2]) 
            out.append({"ref": str(g1), "group": str(g2), "name": "Games–Howell", 
                        "stat": np.nan, "p_raw": p_adj, "p_adj": p_adj}) 
    return out 
def run_t_ind_vs_ref(data: Dict[str, List[float]], ref: str, equal_var: bool, correction: str, exclude: Optional[str] = None) -> List[Dict[str, float]]: 
    out = [] 
    for g in data.keys(): 
        if g == ref or (exclude and g == exclude): continue 
        t_stat, p_val = stats.ttest_ind(data[ref], data[g], equal_var=equal_var) 
        out.append({"ref": ref, "group": g, "name": "Student t" if equal_var else "Welch t", 
                    "stat": float(t_stat), "p_raw": float(p_val)}) 
    p_adj = adjust_pvals([r["p_raw"] for r in out], method=correction) 
    for r, pa in zip(out, p_adj): r["p_adj"] = float(pa) 
    return out 
def run_t_ind_all_pairs(data: Dict[str, List[float]], equal_var: bool, correction: str) -> List[Dict[str, float]]: 
    cats = list(data.keys()) 
    out = [] 
    for i in range(len(cats)): 
        for j in range(i+1, len(cats)): 
            g1, g2 = cats[i], cats[j] 
            t_stat, p_val = stats.ttest_ind(data[g1], data[g2], equal_var=equal_var) 
            out.append({"ref": g1, "group": g2, "name": "Student t" if equal_var else "Welch t", 
                        "stat": float(t_stat), "p_raw": float(p_val)}) 
    p_adj = adjust_pvals([r["p_raw"] for r in out], method=correction) 
    for r, pa in zip(out, p_adj): r["p_adj"] = float(pa) 
    return out 
def run_t_paired(df: pd.DataFrame, mode: str, correction: str, ref: Optional[str] = None, exclude: Optional[str] = None) -> List[Dict[str, float]]: 
    if "subject" not in df.columns: 
        raise ValueError("Paired t-test requires a 'subject' column.") 
    cats = list(df["group"].unique()); out = [] 
    def paired(g1: str, g2: str): 
        a = df[df["group"] == g1][["subject","value"]].rename(columns={"value":"v1"}) 
        b = df[df["group"] == g2][["subject","value"]].rename(columns={"value":"v2"}) 
        merged = pd.merge(a, b, on="subject", how="inner") 
        if len(merged) < 2: return None 
        t_stat, p_val = stats.ttest_rel(merged["v1"].values, merged["v2"].values) 
        return {"ref": g1, "group": g2, "name": "Paired t", "stat": float(t_stat), "p_raw": float(p_val)} 
    if mode == "vs_ref": 
        if not ref: raise ValueError("ref required for paired vs_ref") 
        for g in cats: 
            if g == ref or (exclude and g == exclude): continue 
            res = paired(ref, g) 
            if res: out.append(res) 
    else: 
        for i in range(len(cats)): 
            for j in range(i+1, len(cats)): 
                res = paired(cats[i], cats[j]) 
                if res: out.append(res) 
    p_adj = adjust_pvals([r["p_raw"] for r in out], method=correction) 
    for r, pa in zip(out, p_adj): r["p_adj"] = float(pa) 
    return out 
def run_wilcoxon_paired(df: pd.DataFrame, mode: str, correction: str, ref: Optional[str] = None, exclude: Optional[str] = None) -> List[Dict[str, float]]: 
    if "subject" not in df.columns: 
        raise ValueError("Wilcoxon requires a 'subject' column.") 
    cats = list(df["group"].unique()); out = [] 
    def paired(g1: str, g2: str): 
        a = df[df["group"] == g1][["subject","value"]].rename(columns={"value":"v1"}) 
        b = df[df["group"] == g2][["subject","value"]].rename(columns={"value":"v2"}) 
        merged = pd.merge(a, b, on="subject", how="inner").dropna() 
        if len(merged) < 2: return None 
        try: 
            stat, p_val = stats.wilcoxon(merged["v1"].values, merged["v2"].values, zero_method="wilcox", 
                                         alternative="two-sided", method="auto") 
        except TypeError: 
            stat, p_val = stats.wilcoxon(merged["v1"].values, merged["v2"].values, zero_method="wilcox", 
                                         alternative="two-sided") 
        return {"ref": g1, "group": g2, "name": "Wilcoxon signed-rank", "stat": float(stat), "p_raw": float(p_val)} 
    if mode == "vs_ref": 
        if not ref: raise ValueError("ref required for Wilcoxon vs_ref") 
        for g in cats: 
            if g == ref or (exclude and g == exclude): continue 
            res = paired(ref, g) 
            if res: out.append(res) 
    else: 
        for i in range(len(cats)): 
            for j in range(i+1, len(cats)): 
                res = paired(cats[i], cats[j]) 
                if res: out.append(res) 
    p_adj = adjust_pvals([r["p_raw"] for r in out], method=correction) 
    for r, pa in zip(out, p_adj): r["p_adj"] = float(pa) 
    return out 
def run_t_one_sample(df: pd.DataFrame, mu: float) -> List[Dict[str, float]]: 
    out = [] 
    for g, sub in df.groupby("group"): 
        t_stat, p_val = stats.ttest_1samp(sub["value"].values, popmean=mu) 
        out.append({"ref": g, "group": f"μ={mu}", "name": "One-sample t", 
                    "stat": float(t_stat), "p_raw": float(p_val), "p_adj": float(p_val), "single": True}) 
    return out 
# Two‑way ANOVA 
def run_two_way_anova(df: pd.DataFrame, factor_a: str, factor_b: str): 
    if not _HAS_SM: 
        raise ImportError("Two-way ANOVA requires 'statsmodels'.") 
    for col in [factor_a, factor_b, "value"]: 
        if col not in df.columns: 
            raise ValueError(f"Two-way ANOVA requires columns '{factor_a}', '{factor_b}', and 'value' in the table.") 
    model = ols(f'value ~ C({factor_a}) * C({factor_b})', data=df).fit() 
    anova_tbl = sm.stats.anova_lm(model, typ=2) 
    print("\nTwo-way ANOVA (Type II SS) — main effects and interaction:") 
    print(anova_tbl) 
    return anova_tbl, model 
def run_friedman(df: pd.DataFrame): 
    if "subject" not in df.columns: 
        raise ValueError("Friedman test requires a 'subject' column.") 
    wide = df.pivot_table(index="subject", columns="group", values="value", aggfunc='mean') 
    wide = wide.dropna(axis=0, how="any") 
    if wide.shape[1] < 3 or wide.shape[0] < 2: 
        raise ValueError("Friedman requires ≥3 groups and ≥2 complete subjects.") 
    arrays = [wide[c].values for c in wide.columns] 
    stat, p = stats.friedmanchisquare(*arrays) 
    print(f"\nFriedman test: χ²_F={float(stat):.3f}, p={float(p):.3e} (subjects n={wide.shape[0]}; groups={list(wide.columns)})") 
    return stat, p, list(wide.columns) 
# ---------------------------------------------------------------------
# Histogram panel 
def parse_bins_spec(spec: str) -> object: 
    s = (spec or "").strip().lower() 
    if s in {"auto","fd","sturges","doane","scott","rice","sqrt"}: 
        return s 
    try: 
        n = int(float(s)) 
        return max(1, n) 
    except: 
        return "auto" 
def plot_histograms_panel( 
    categories: List[str], 
    data: Dict[str, List[float]], 
    colors: Dict[str, str], 
    max_groups: int = 30, 
    bins_spec: str = "auto", 
    title: str = "Histograms per group" 
): 
    groups_with_data = [g for g in categories if len(data.get(g, [])) > 0] 
    if len(groups_with_data) == 0: 
        print("No groups with data for histograms.") 
        return 
    groups_with_data = groups_with_data[:max_groups] 
    n = len(groups_with_data) 
    cols = min(5, n) 
    rows = int(np.ceil(n / cols)) 
    bins = parse_bins_spec(bins_spec) 
    fig, axes = plt.subplots(rows, cols, figsize=(cols*2.6, rows*2.2), squeeze=False) 
    for idx, g in enumerate(groups_with_data): 
        r = idx // cols 
        c = idx % cols 
        ax = axes[r][c] 
        vals = np.asarray(data[g], dtype=float) 
        ax.hist(vals, bins=bins, color=colors.get(g, "#777777"), alpha=0.85, edgecolor="white") 
        ax.set_title(f"{g} (n={len(vals)})", fontsize=9) 
        ax.tick_params(axis="both", labelsize=8) 
        ax.grid(False) 
    for idx in range(n, rows * cols): 
        r = idx // cols 
        c = idx % cols 
        axes[r][c].set_visible(False) 
    fig.suptitle(title, fontsize=10) 
    fig.tight_layout(rect=[0, 0, 1, 0.96]) 
# ---------------------------------------------------------------------
# Series helpers & plotting 
def series_levels(df: pd.DataFrame, series_factor: Optional[str]) -> List[str]: 
    if not series_factor or series_factor not in df.columns: 
        return [] 
    levels = list(map(str, sorted(df[series_factor].dropna().astype(str).unique()))) 
    return levels 
def build_series_means(categories: List[str], df: pd.DataFrame, series_factor: Optional[str]) -> Dict[str, np.ndarray]: 
    if not series_factor or series_factor not in df.columns: 
        result = {"All": np.array([df[df["group"] == g]["value"].mean() for g in categories], dtype=float)} 
        return result 
    levels = series_levels(df, series_factor) 
    out: Dict[str, np.ndarray] = {} 
    for lvl in levels: 
        means = [] 
        sub = df[df[series_factor].astype(str) == lvl] 
        for g in categories: 
            vals = sub[sub["group"] == g]["value"].dropna()
            means.append(vals.mean() if len(vals) else np.nan) 
        out[str(lvl)] = np.array(means, dtype=float) 
    return out 

def build_series_sems(categories: List[str], df: pd.DataFrame, series_factor: Optional[str]) -> Dict[str, np.ndarray]: 
    if not series_factor or series_factor not in df.columns: 
        sems = []
        for g in categories:
            vals = df[df["group"] == g]["value"].dropna().to_numpy(dtype=float)
            sems.append(np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        return {"All": np.array(sems, dtype=float)} 
    levels = series_levels(df, series_factor) 
    out: Dict[str, np.ndarray] = {} 
    for lvl in levels: 
        sems = [] 
        sub = df[df[series_factor].astype(str) == lvl] 
        for g in categories: 
            vals = sub[sub["group"] == g]["value"].dropna().to_numpy(dtype=float)
            sems.append(np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        out[str(lvl)] = np.array(sems, dtype=float) 
    return out 
def build_group_x(categories: List[str], df: pd.DataFrame, x_col: Optional[str]) -> np.ndarray: 
    if not x_col or x_col not in df.columns: 
        return np.arange(len(categories), dtype=float) 
    col = df[x_col] 
    if not pd.api.types.is_numeric_dtype(col.dropna().infer_objects()): 
        return np.arange(len(categories), dtype=float) 
    xs = [] 
    for g in categories: 
        vals = df[df["group"] == g][x_col].dropna().astype(float) 
        xs.append(vals.mean() if len(vals) else np.nan) 
    xs = np.array(xs, dtype=float) 
    if np.isnan(xs).sum() > max(0, len(xs)//3): 
        return np.arange(len(categories), dtype=float) 
    return xs 
def plot_box(ax, categories, data, colors): 
    """ Boxplot aligned to 0..N-1 with fixed xlim to match bracket x-positions. """ 
    import numpy as np 
    vals = [np.asarray(data[c], dtype=float) for c in categories] 
    pos = np.arange(len(categories), dtype=float) # 0-based alignment 
    _lw = float(plt.rcParams.get("axes.linewidth", 1.5))
    # Prism default box & whiskers: min to max, black lines, pastel box
    bp = ax.boxplot( 
        vals, 
        positions=pos, 
        patch_artist=True, 
        widths=0.55,
        whis=(0, 100),
        showfliers=False,
        boxprops=dict(linewidth=bar_outline(PRISM_INK, _lw)[1], edgecolor=bar_outline(PRISM_INK, _lw)[0]),
        whiskerprops=dict(linewidth=_lw, color=PRISM_INK),
        capprops=dict(linewidth=_lw, color=PRISM_INK),
        medianprops=dict(linewidth=_lw + 0.5, color=PRISM_INK),
    ) 
    for patch, cat in zip(bp['boxes'], categories): 
        patch.set_facecolor(prism_fill(colors.get(cat, "#999999"))) 
        _be, _bw = bar_outline(PRISM_INK, _lw, cat)
        patch.set_edgecolor(_be)
        patch.set_linewidth(_bw)
    for i, cat in enumerate(categories):
        if len(vals[i]):
            offs = prism_swarm_offsets(vals[i], 0.09, max(1e-9, (np.nanmax(np.concatenate([v for v in vals if len(v)])) or 1) * 0.035), 0.22)
            _pe, _pw = point_outline(PRISM_INK, 0.7, cat)
            ax.scatter(pos[i] + offs, vals[i], s=22, color=POINT_COLORS.get(cat, colors.get(cat, "#999999")),
                       edgecolors=_pe, linewidths=_pw, zorder=3, clip_on=False)
    # Pin x-axis 
    ax.set_xlim(-0.6, len(categories) - 0.4) 
    ax.margins(x=0) 
    prism_xticklabels(ax, categories, pos) 
    ax.autoscale(enable=False, axis="x") 
    return ax 
def plot_violin(ax, categories, data, colors): 
    """ Violin plot aligned to 0..N-1 with fixed xlim to match bracket x-positions. """ 
    import numpy as np 
    vals = [np.asarray(data[c], dtype=float) for c in categories] 
    pos = np.arange(len(categories), dtype=float) 
    v = ax.violinplot( 
        vals, 
        positions=pos, 
        showmeans=False, 
        showmedians=True, 
        showextrema=True 
    ) 
    _lw = float(plt.rcParams.get("axes.linewidth", 1.5))
    for i, body in enumerate(v['bodies']): 
        body.set_facecolor(prism_fill(colors.get(categories[i], "#999999"))) 
        body.set_alpha(1.0) 
        _be, _bw = bar_outline(PRISM_INK, _lw, categories[i])
        body.set_edgecolor(_be) 
        body.set_linewidth(_bw)
    for k in ("cmins", "cmaxes", "cbars"): 
        if k in v: 
            v[k].set_visible(False)
    if "cmedians" in v:
        v["cmedians"].set_visible(False)
    # Prism violin: dashed median, dotted quartiles
    for i, arr in enumerate(vals):
        if len(arr) == 0:
            continue
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        for yv, ls, lw in ((med, (0, (4, 2)), _lw), (q1, (0, (1, 1.5)), _lw * 0.9), (q3, (0, (1, 1.5)), _lw * 0.9)):
            ax.plot([pos[i] - 0.18, pos[i] + 0.18], [yv, yv], color=PRISM_INK, lw=lw, ls=ls, zorder=3)
    ax.set_xlim(-0.6, len(categories) - 0.4) 
    ax.margins(x=0) 
    prism_xticklabels(ax, categories, pos) 
    ax.autoscale(enable=False, axis="x") 
    return ax 
def plot_strip(ax, categories, data, colors, jitter=0.08): 
    """Prism 'scatter dot plot': beeswarm dots, black mean line and SEM."""
    x = np.arange(len(categories)) 
    _lw = float(plt.rcParams.get("axes.linewidth", 1.5))
    allv = np.concatenate([np.asarray(data[c], dtype=float) for c in categories if len(data[c])]) if categories else np.array([1.0])
    _span = float(np.nanmax(allv) - min(0.0, float(np.nanmin(allv)))) or 1.0
    for i, cat in enumerate(categories): 
        y = np.asarray(data[cat], dtype=float) 
        y = y[np.isfinite(y)]
        if y.size == 0:
            continue
        offs = prism_swarm_offsets(y, 0.10, _span * 0.035, 0.28)
        pc = POINT_COLORS.get(cat, colors.get(cat, "#999999"))
        _pe, _pw = point_outline(PRISM_INK, 0.8, cat)
        ax.scatter(x[i] + offs, y, s=32, color=pc,
                   edgecolors=_pe, linewidths=_pw, alpha=1.0, zorder=3, clip_on=False) 
        m = float(np.mean(y))
        sem = float(np.std(y, ddof=1) / np.sqrt(len(y))) if len(y) > 1 else 0.0
        ax.plot([x[i] - 0.25, x[i] + 0.25], [m, m], color=ERROR_COLORS.get(cat, PRISM_INK), lw=_lw + 0.5, zorder=4)
        ax.errorbar(x[i], m, yerr=sem, fmt="none", ecolor=ERROR_COLORS.get(cat, PRISM_INK),
                    elinewidth=_lw, capsize=7, capthick=_lw, zorder=4)
    ax.set_xlim(-0.6, len(categories) - 0.4)
    prism_xticklabels(ax, categories, x) 
    return ax 

def _set_hardcoded_bar_gap(ax, x_positions, bar_width=0.70):
    """Keep a fixed, hardcoded visual gap between the y-axis and nearest bar."""
    x_positions = np.asarray(x_positions, dtype=float)
    if len(x_positions) == 0:
        return
    hardcoded_gap = 0.25  # Prism-like air between the y-axis and the first column
    half_width = float(bar_width) / 2.0
    ax.set_xlim(float(x_positions[0]) - half_width - hardcoded_gap,
                float(x_positions[-1]) + half_width + hardcoded_gap)
    ax.margins(x=0)
    ax.autoscale(enable=False, axis="x")

def plot_mean_ci(ax, categories, means, ci_half, colors, bar=False, line=False, ci_label="95% CI"): 
    x = np.arange(len(categories)) 
    bar_width = 0.70
    if bar: 
        for i, cat in enumerate(categories): 
            _be, _bw = bar_outline(EDGE_COLORS.get(cat, "#444444"), 0, cat)
            ax.bar(x[i], means[i], width=bar_width, color=colors.get(cat, "#999999"),
                   edgecolor=_be,
                   linewidth=_bw,
                   hatch=clean_hatch(HATCHES.get(cat, "")), alpha=0.80, zorder=1) 
        for i, cat in enumerate(categories):
            ax.errorbar(x[i], means[i], yerr=ci_half[i], fmt="None",
                        ecolor=ERROR_COLORS.get(cat, "black"),
                        elinewidth=1.5, capsize=6, capthick=1.5, zorder=2,
                        label=(ci_label if i == 0 else None))
    elif line: 
        ax.plot(x, means, color="#333333", marker=None, lw=1.8, zorder=2, label="Mean")
        for i, cat in enumerate(categories):
            ax.plot(x[i], means[i], marker="o",
                    color=POINT_COLORS.get(cat, "#333333"),
                    markeredgecolor=point_outline(POINT_COLORS.get(cat, "#333333"), 1.0, cat)[0],
                    markeredgewidth=point_outline(POINT_COLORS.get(cat, "#333333"), 1.0, cat)[1],
                    zorder=3)
            ax.errorbar(x[i], means[i], yerr=ci_half[i], fmt="None",
                        ecolor=ERROR_COLORS.get(cat, "#333333"),
                        elinewidth=1.2, capsize=5, capthick=1.2, zorder=2,
                        label=(ci_label if i == 0 else None))
    else: 
        _lw = float(plt.rcParams.get("axes.linewidth", 1.5))
        for i, cat in enumerate(categories):
            ax.errorbar(x[i], means[i], yerr=ci_half[i], fmt="o",
                        color=POINT_COLORS.get(cat, colors.get(cat, "#333333")),
                        markeredgecolor=point_outline(PRISM_INK, 0.9, cat)[0],
                        markeredgewidth=point_outline(PRISM_INK, 0.9, cat)[1], markersize=8,
                        ecolor=ERROR_COLORS.get(cat, PRISM_INK),
                        elinewidth=_lw, capsize=7, capthick=_lw, zorder=3,
                        label=(ci_label if i == 0 else None))
        ax.set_xlim(-0.6, len(categories) - 0.4)
    prism_xticklabels(ax, categories, x) 
    if bar:
        _set_hardcoded_bar_gap(ax, x, bar_width)
    return ax 

def plot_line_means(ax, categories, means): 
    x = np.arange(len(categories)) 
    ax.plot(x, means, marker="o", color="#2F3B52", lw=1.8) 
    ax.set_xticks(x) 
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=8) 
    return ax 
def plot_area_quartiles(ax, categories, data): 
    x = np.arange(len(categories)) 
    q1, q2, q3 = [], [], [] 
    for c in categories: 
        arr = np.asarray(data[c], dtype=float) 
        if arr.size == 0: 
            q1.append(0.0); q2.append(0.0); q3.append(0.0) 
        else: 
            q1.append(float(np.percentile(arr, 25))) 
            q2.append(float(np.percentile(arr, 50))) 
            q3.append(float(np.percentile(arr, 75))) 
    q1 = np.asarray(q1); q2 = np.asarray(q2); q3 = np.asarray(q3) 
    layer_colors = (active_palette() * 3)[:3] 
    ax.fill_between(x, 0, q1, color=layer_colors[0], alpha=0.85, label="Q1 (25th)") 
    ax.fill_between(x, q1, q2, color=layer_colors[1], alpha=0.85, label="Median band") 
    ax.fill_between(x, q2, q3, color=layer_colors[2], alpha=0.85, label="Q3 band") 
    ax.set_xticks(x) 
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=8) 
    return ax 
def plot_multi_lines(ax, x_vec: np.ndarray, categories: List[str], series_means: Dict[str, np.ndarray], colors: Dict[str, str], series_sems: Optional[Dict[str, np.ndarray]] = None, point_colors: Optional[Dict[str, str]] = None, error_colors: Optional[Dict[str, str]] = None, x_axis_label: str = "", xtick_fontsize: float = 10, ytick_fontsize: float = 10): 
    # Distinct markers for each series (matching GraphPad Prism conventions)
    prism_markers = ["o", "s", "^", "v", "D", "p", "P", "*", "X", "h"]
    # Distinct default palette matching fluorescence / pharmacological standards
    prism_palette = active_palette()
    
    x_positions = x_vec if (x_vec is not None and np.all(np.isfinite(x_vec))) else np.arange(len(categories))
    
    for i, (series, y) in enumerate(series_means.items()): 
        marker = prism_markers[i % len(prism_markers)]
        col = colors.get(series) if (colors and series in colors) else prism_palette[i % len(prism_palette)]
        pt_col = (point_colors.get(series) if (point_colors and series in point_colors) else col)
        ec_col = (error_colors.get(series) if (error_colors and series in error_colors) else col)
        
        yerr = None
        if series_sems is not None and series in series_sems:
            yerr = series_sems[series]
            
        if yerr is not None:
            ax.errorbar(
                x_positions, y, yerr=yerr,
                label=str(series),
                color=col,
                marker=marker,
                markerfacecolor=pt_col,
                markeredgecolor=point_outline(PRISM_INK, 0.9, series)[0],
                markeredgewidth=point_outline(PRISM_INK, 0.9, series)[1],
                markersize=7.5,
                linewidth=1.6,
                capsize=4,
                capthick=1.4,
                elinewidth=1.4,
                ecolor=ec_col,
                clip_on=False,
                zorder=3 + i
            )
        else:
            ax.plot(
                x_positions, y,
                marker=marker,
                markerfacecolor=pt_col,
                markeredgecolor=point_outline(PRISM_INK, 0.9, series)[0],
                markeredgewidth=point_outline(PRISM_INK, 0.9, series)[1],
                markersize=7.5,
                lw=1.6,
                color=col,
                label=str(series),
                clip_on=False,
                zorder=3 + i
            )
            
    # External legend added after plotting.
    ax.set_xticks(x_positions) 
    ax.set_xticklabels(categories, rotation=0 if len(str(categories[0])) <= 4 else 45, ha="center" if len(str(categories[0])) <= 4 else "right", fontsize=xtick_fontsize, fontweight="bold")
    if x_axis_label:
        ax.set_xlabel(x_axis_label, fontsize=12, fontweight="bold", labelpad=6)
    # If 0 is on the x-axis, align it directly under the vertical y-axis
    if len(x_positions) > 0:
        first_cat = str(categories[0]).strip().lower() if categories else ""
        starts_at_zero = np.isclose(x_positions[0], 0.0) or first_cat == "0" or (first_cat.startswith("0") and (len(first_cat) == 1 or not first_cat[1].isdigit()))
        if starts_at_zero:
            ax.set_xlim(left=0.0)
    return ax 
def plot_multi_areas(ax, x_vec: np.ndarray, categories: List[str], series_means: Dict[str, np.ndarray], colors: Dict[str, str]): 
    for series, y in series_means.items(): 
        col = colors.get(series, "#4E79A7") 
        ax.fill_between(x_vec, y, 0, color=col, alpha=0.35, step=None, label=str(series)) 
        ax.plot(x_vec, y, color=col, lw=1.2) 
    ax.set_xticks(x_vec if np.all(np.isfinite(x_vec)) else np.arange(len(categories))) 
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=8) 
    return ax 
def plot_pie(ax, categories: List[str], data: Dict[str, List[float]], colors: Dict[str, str], value_mode: str = "sum"): 
    if not categories: 
        ax.text(0.5, 0.5, "No groups to plot", ha="center", va="center", fontsize=12) 
        return ax 
    if value_mode == "count": 
        sizes = [len(data.get(c, [])) for c in categories] 
    else: 
        sizes = [float(np.nansum(np.asarray(data.get(c, []), dtype=float))) for c in categories] 
    total = sum(sizes) 
    if not np.isfinite(total) or total <= 0: 
        sizes = [len(data.get(c, [])) for c in categories] 
        total = sum(sizes) 
    if total <= 0: 
        ax.text(0.5, 0.5, "All groups empty", ha="center", va="center", fontsize=12) 
        return ax 
    col_list = [colors.get(c, "#999999") for c in categories] 
    ax.pie( 
        sizes, 
        labels=categories, 
        autopct='%1.1f%%', 
        colors=col_list, 
        startangle=90, 
        pctdistance=0.75, 
        labeldistance=1.05, 
        wedgeprops={'linewidth': 1, 'edgecolor': 'white'} 
    ) 
    ax.axis('equal') 
    return ax 
def run_and_plot_regressions(ax, x_vec: np.ndarray, categories: List[str], 
                              series_means: Dict[str, np.ndarray], colors: Dict[str, str]): 
    print("\n=== Linear regressions (per series) ===") 
    r2_values = [] 
    for series, y in series_means.items(): 
        x = np.asarray(x_vec, dtype=float) 
        mask = np.isfinite(x) & np.isfinite(y) 
        if mask.sum() < 2: 
            print(f" {series}: insufficient points for regression.") 
            continue 
        res = stats.linregress(x[mask], y[mask]) 
        a = float(res.intercept) 
        b = float(res.slope) 
        r2 = float(res.rvalue**2) 
        p = float(res.pvalue) 
        r2_values.append(r2) 
        print(f" {series}: y = {a:.4g} + {b:.4g}·x \n R²={r2:.4f}, p={p:.3e}") 
        xfit = np.linspace(np.nanmin(x[mask]), np.nanmax(x[mask]), 200) 
        yfit = a + b * xfit 
        col = colors.get(series, "#2F3B52") 
        ax.plot(xfit, yfit, lw=2.0, color=col, label=str(series)) 
        ax.scatter(x[mask], y[mask], s=28, color=col, edgecolor="#333333", zorder=3) 
    if r2_values: 
        reg_name = "Regression (series)" 
        r2_min = min(r2_values); r2_max = max(r2_values) 
        corner_text = f"{reg_name}\nR² range: {r2_min:.3f}–{r2_max:.3f}" 
        ax.text( 
            0.99, 0.99, corner_text, 
            transform=ax.transAxes, ha="right", va="top", 
            fontsize=10, color="#1f1f1f", 
            bbox=dict(facecolor="white", edgecolor="#888", 
                      boxstyle="round,pad=0.3", alpha=0.85) 
        ) 
    ax.set_xticks(x_vec if np.all(np.isfinite(x_vec)) else np.arange(len(categories))) 
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=8) 
    return ax 
def run_and_plot_regression_global(ax, x_vec: np.ndarray, categories: List[str], 
                                   y_means: np.ndarray, color: str = "#2F3B52"): 
    x = np.asarray(x_vec, dtype=float) 
    y = np.asarray(y_means, dtype=float) 
    mask = np.isfinite(x) & np.isfinite(y) 
    if mask.sum() < 2: 
        ax.text(0.5, 0.5, "Not enough points for regression", transform=ax.transAxes, 
                ha="center", va="center", fontsize=10, color="red") 
        return ax 
    res = stats.linregress(x[mask], y[mask]) 
    a = float(res.intercept); b = float(res.slope) 
    r2 = float(res.rvalue**2); p = float(res.pvalue) 
    xfit = np.linspace(np.nanmin(x[mask]), np.nanmax(x[mask]), 200) 
    yfit = a + b * xfit 
    label = f"Regression (global), R²={r2:.3f}" 
    ax.plot(xfit, yfit, lw=2.0, color=color, label=label) 
    ax.scatter(x[mask], y[mask], s=28, color=color, edgecolor="#333333", zorder=3) 
    corner_text = f"Regression (global)\nR²: {r2:.3f}" 
    ax.text( 
        0.99, 0.99, corner_text, 
        transform=ax.transAxes, ha="right", va="top", 
        fontsize=10, color="#1f1f1f", 
        bbox=dict(facecolor="white", edgecolor="#888", boxstyle="round,pad=0.3", alpha=0.85) 
    ) 
    ax.set_xticks(x_vec if np.all(np.isfinite(x_vec)) else np.arange(len(categories))) 
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=8) 
    return ax 
# ---------------------------------------------------------------------
# Execute analysis 
# ---------------------------------------------------------------------------
# Tiered significance-bracket stacking (Origin/Prism-style pyramid layout).
# Wider brackets are forced STRICTLY above any shorter bracket whose x-range
# they overlap, so an A-C bracket always rides on top of A-B and B-C instead
# of colliding at the same height.
# ---------------------------------------------------------------------------
def _bracket_x_overlaps(b1, b2, eps=1e-9):
    lo1, hi1 = min(b1["x1"], b1["x2"]), max(b1["x1"], b1["x2"])
    lo2, hi2 = min(b2["x1"], b2["x2"]), max(b2["x1"], b2["x2"])
    return not (hi1 < lo2 - eps or hi2 < lo1 - eps)

def _tiered_stack_brackets(comparisons, stack_step, collision_k):
    """Sort shortest->longest, then place each bracket strictly above every
    already-placed bracket whose x-range it overlaps."""
    comparisons = sorted(
        comparisons,
        key=lambda d: (abs(d["x2"] - d["x1"]), d.get("base_y", 0.0)),
    )
    min_gap = stack_step * max(1.0, float(collision_k))
    placed = []
    for c in comparisons:
        y = c["base_y"]
        overlapping_ys = [b["y"] for b in placed if _bracket_x_overlaps(c, b)]
        if overlapping_ys:
            y = max(y, max(overlapping_ys) + min_gap)
        placed.append({"x1": c["x1"], "x2": c["x2"], "y": y, "text": c["text"]})
    return placed

def _bracket_xy(x1, x2, y, line_h, style, bar_tops=None, base_gap=0.0):
    """Return (xs, ys) for a significance bracket line.
    Styles: "line" (top only), "ticks" (short end ticks),
            "ticks_long" (end ticks reaching just above highest bar between x1..x2).
    Back-compat aliases: full->ticks, top->line, top_ticks->ticks.
    """
    s = (style or "ticks").strip().lower()
    aliases = {"full": "ticks", "top": "line", "top_ticks": "ticks"}
    s = aliases.get(s, s)
    top_y = y + line_h
    if s == "line":
        return [x1, x2], [top_y, top_y]
    if s == "ticks_long" and bar_tops is not None:
        gap = max(base_gap * 0.25, line_h * 0.15)
        def _base_for(xi):
            try:
                bt = bar_tops[int(round(xi))]
            except Exception:
                bt = y
            b = bt + gap
            if b >= top_y:
                b = top_y - line_h * 0.15
            return b
        b1 = _base_for(x1); b2 = _base_for(x2)
        return ([x1, x1, x2, x2], [b1, top_y, top_y, b2])
    # "ticks" short end ticks
    t = line_h * 0.45
    return ([x1, x1, x2, x2], [top_y - t, top_y, top_y, top_y - t])
def draw_cross_graph_bracket(fig, ax1, ax2, x1, x2, y, text, line_h=0.02, style="full"): 
    """Draw a significance bracket spanning two subplots.""" 
    p1 = ax1.transData.transform((x1, y)) 
    p2 = ax2.transData.transform((x2, y)) 
    inv = fig.transFigure.inverted() 
    fp1 = inv.transform(p1) 
    fp2 = inv.transform(p2) 
    s = (style or "full").strip().lower()
    if s == "top":
        xs = [fp1[0], fp2[0]]; ys = [fp1[1]+line_h, fp2[1]+line_h]
    elif s == "top_ticks":
        t = line_h * 0.45
        xs = [fp1[0], fp1[0], fp2[0], fp2[0]]
        ys = [fp1[1]+line_h-t, fp1[1]+line_h, fp2[1]+line_h, fp2[1]+line_h-t]
    else:
        xs = [fp1[0], fp1[0], fp2[0], fp2[0]]
        ys = [fp1[1], fp1[1]+line_h, fp2[1]+line_h, fp2[1]]
    line = plt.Line2D(xs, ys, transform=fig.transFigure, color='black', lw=1.2, zorder=10) 
    fig.add_artist(line) 
    fig.text((fp1[0]+fp2[0])/2, fp1[1]+line_h, text, 
             ha='center', va='bottom', fontsize=8, color='black') 
def _parse_lw_early(cfg, default=1.5):
    for k in ("y_axis_linewidth", "axis_linewidth", "x_axis_linewidth"):
        try:
            v = float(str(cfg.get(k) or "").strip())
            if v > 0:
                return v
        except Exception:
            pass
    return default


def execute_analysis(cfg: Dict[str, str], data_dict: Dict[str, List[float]], df_data: pd.DataFrame, result_hook=None): 
    """ 
    UPDATED: 
    - Analysis uses full data (categories_all, data_dict, df_data). 
    - Plotting uses filtered selection (categories_plot, data_plot, df_plot) based on: 
      cfg["selected_groups"] and cfg["hide_deselected_plot"]. 
    - Calls result_hook({"pairwise_results": ..., "alpha": ...}) when done. 
    """ 
    # ---- selection for plotting vs analysis universe ---- 
    categories_all = list(data_dict.keys()) 
    default_ref = cfg["default_ref"] if cfg["default_ref"] else ("-dox" if "-dox" in categories_all else (categories_all[0] if categories_all else "")) 
    ref = cfg["ref"] if cfg["ref"] else default_ref 
    exclude_vs = cfg["exclude"] if cfg["exclude"] else None 
    def _get_float(val: str, default: float) -> float: 
        try: return float(val) 
        except: return default 
    try: alpha = float(cfg["alpha"]) 
    except Exception: alpha = 0.05 
    try: mu_val = float(cfg["mu"]) 
    except Exception: mu_val = 0.0 
    y_min_str = (cfg.get("y_min") or "").strip() 
    y_max_str = (cfg.get("y_max") or "").strip() 
    y_min_user = None 
    y_max_user = None 
    if y_min_str != "": 
        try: y_min_user = float(y_min_str) 
        except: y_min_user = None 
    if y_max_str != "": 
        try: y_max_user = float(y_max_str) 
        except: y_max_user = None 
    if y_min_user is not None and y_max_user is not None and y_max_user <= y_min_user: 
        print("[Y-axis] Provided y_max <= y_min; ignoring custom limits.") 
        y_min_user = None; y_max_user = None 
    y_axis_label = cfg.get("y_label", "Value") or "Value" 
    sig_marker_mode = (cfg.get("sig_marker_mode") or "asterisks").strip() 
    def _fs(v, d):
        try:
            f = float(str(v).strip());  return f if f > 0 else d
        except Exception:
            return d
    _yls_fs = _fs(cfg.get("y_label_fontsize"), 14)
    _ytk_fs = _fs(cfg.get("y_tick_fontsize"), 12)
    _ylabel_pad = _fs(cfg.get("y_label_pad"), 8)
    _xls_fs = _fs(cfg.get("x_label_fontsize"), 14)
    _xtk_fs = _fs(cfg.get("x_tick_fontsize"), 12)
    _sig_fs = _fs(cfg.get("sig_fontsize"), 12)
    base_gap_factor = _get_float(cfg["base_gap_factor"], 0.06) 
    stack_step_factor= _get_float(cfg["stack_step_factor"], 0.09) 
    line_height_factor= _get_float(cfg["line_height_factor"],0.025) 
    collision_k = _get_float(cfg["collision_k"], 0.75) 
    top_margin_factor= _get_float(cfg["top_margin_factor"], 0.12) 
    try: 
        set_active_scheme(cfg.get("color_scheme", ACTIVE_SCHEME["name"]))
        colors_cat = json.loads(cfg.get("colors_json","{}")) 
        if not isinstance(colors_cat, dict): colors_cat = {} 
    except Exception: 
        colors_cat = {} 
    colors_cat = ensure_colors_for_keys(categories_all, colors_cat) 
    # Pull per-group infill patterns + pattern colors from cfg, then auto-fill
    # any missing patterns so every category gets a unique one.
    try:
        user_hatches = json.loads(cfg.get("hatches_json", "{}")) or {}
        if not isinstance(user_hatches, dict): user_hatches = {}
    except Exception:
        user_hatches = {}
    try:
        user_hatch_colors = json.loads(cfg.get("hatch_colors_json", "{}")) or {}
        if not isinstance(user_hatch_colors, dict): user_hatch_colors = {}
    except Exception:
        user_hatch_colors = {}
    HATCHES.clear()
    HATCHES.update({k: v for k, v in user_hatches.items() if isinstance(v, str)})
    # Do not auto-assign patterns. Bars are plain unless the user picks one.
    # Pattern color = matplotlib hatch color, which follows the patch edgecolor.
    EDGE_COLORS.clear()
    for k, v in user_hatch_colors.items():
        if isinstance(v, str) and v.startswith("#") and len(v) in (4, 7):
            EDGE_COLORS[k] = v
    try:
        user_error_colors = json.loads(cfg.get("error_colors_json", "{}")) or {}
        if not isinstance(user_error_colors, dict): user_error_colors = {}
    except Exception:
        user_error_colors = {}
    try:
        user_point_colors = json.loads(cfg.get("point_colors_json", "{}")) or {}
        if not isinstance(user_point_colors, dict): user_point_colors = {}
    except Exception:
        user_point_colors = {}
    ERROR_COLORS.clear()
    for k, v in user_error_colors.items():
        if isinstance(v, str) and v.startswith("#") and len(v) in (4, 7):
            ERROR_COLORS[k] = v
    OUTLINE["mode"] = (cfg.get("outline_mode") or "None").strip() or "None"
    OUTLINE_COLORS.clear()
    try:
        _ocs = json.loads(cfg.get("outline_colors_json", "{}")) or {}
        if isinstance(_ocs, dict):
            for k, v in _ocs.items():
                if isinstance(v, str) and v.startswith("#") and len(v) in (4, 7):
                    OUTLINE_COLORS[k] = v
    except Exception:
        pass
    _oc = (cfg.get("outline_color") or "#000000").strip()
    OUTLINE["color"] = _oc if (_oc.startswith("#") and len(_oc) in (4, 7)) else "#000000"
    try:
        OUTLINE["width"] = max(0.0, float(str(cfg.get("outline_width") or "1").strip()))
    except Exception:
        OUTLINE["width"] = 1.0
    OUTLINE["points"] = str(cfg.get("outline_points", "True")) == "True"
    OUTLINE["bars"] = str(cfg.get("outline_bars", "True")) == "True"
    POINT_COLORS.clear()
    for k, v in user_point_colors.items():
        if isinstance(v, str) and v.startswith("#") and len(v) in (4, 7):
            POINT_COLORS[k] = v
    xlsx_path = (cfg.get("export_xlsx") or "").strip() 
    excel_writer = None 
    _excel_sheets_written = 0 
    def _write_xlsx(df: pd.DataFrame, sheet_name: str): 
        nonlocal excel_writer, _excel_sheets_written 
        if not xlsx_path: 
            return 
        if excel_writer is None: 
            try: 
                excel_writer = pd.ExcelWriter(xlsx_path, engine="openpyxl") 
            except Exception as e: 
                print(f"\n[Excel] Could not create workbook '{xlsx_path}': {e}") 
                return 
        sheet = (sheet_name or "Sheet1")[:31] 
        try: 
            df.to_excel(excel_writer, sheet_name=sheet, index=False) 
            _excel_sheets_written += 1 
        except Exception as e: 
            print(f"\n[Excel] Failed to write sheet '{sheet}': {e}") 
    # ---- selection flags from cfg for plotting ---- 
    selected_csv = (cfg.get("selected_groups") or "").strip() 
    hide_deselected_flag = (cfg.get("hide_deselected_plot", "False").lower() == "true") 
    selected_set = set([s for s in selected_csv.split(",") if s]) if selected_csv else set(categories_all) 
    # ---- honor user-specified group order (NEW) ---- 
    order_csv = (cfg.get("group_order") or "").strip() 
    order_list = [s.strip() for s in order_csv.split(",")] if order_csv else [] 
    order_list = [g for g in order_list if g in categories_all] 
    if order_list: 
        if hide_deselected_flag: 
            base = [g for g in order_list if g in selected_set] 
        else: 
            base = order_list[:] 
        tail = [g for g in categories_all if g not in base and ((not hide_deselected_flag) or (g in selected_set))] 
        categories_plot = base + tail 
    else: 
        categories_plot = [g for g in categories_all if (not hide_deselected_flag) or (g in selected_set)] 
    data_plot = {g: data_dict[g] for g in categories_plot} 
    df_plot = df_data[df_data["group"].isin(categories_plot)].copy() 
    # ---- Helper to deliver hook safely ---- 
    def _deliver_hook(pairwise_results_list): 
        if result_hook is not None: 
            try: 
                result_hook({"pairwise_results": pairwise_results_list or [], "alpha": alpha}) 
            except Exception: 
                pass 
    # ========== ANALYSIS (uses full data — categories_all, data_dict, df_data) ========== 
    only_plot = (cfg["analysis"] == "None") 
    if not only_plot: 
        diagnostics(data_dict) 
    pairwise_results: List[Dict[str, float]] = [] 
    single_annos: List[Dict[str, float]] = [] 
    ph = cfg["posthoc"]; scope = cfg["scope"]; correction = cfg["correction"] 
    if not only_plot: 
        if cfg["analysis"] == "Normality (all)": 
            normality_results = run_normality_all(data_dict, alpha=alpha) 
            rows = flatten_normality_results(normality_results) 
            if cfg["export_csv"]: 
                pd.DataFrame(rows).to_csv(cfg["export_csv"], index=False) 
                print(f"\nExported normality table to: {cfg['export_csv']}") 
            _write_xlsx(pd.DataFrame(rows), "normality") 
            root_tmp = tk.Tk(); root_tmp.withdraw() 
            show_normality_table(rows, title=f"Normality tests (alpha={alpha})") 
            root_tmp.mainloop() 
            qq_plot_groups(data_dict, title="Q–Q plots (Normality check)") 
            plt.ion(); plt.show(block=True) 
            if excel_writer is not None: 
                try: 
                    cfg_df = pd.DataFrame(sorted(cfg.items()), columns=["key","value"]) 
                    cfg_df.to_excel(excel_writer, sheet_name="config", index=False) 
                    df_data.to_excel(excel_writer, sheet_name="raw_data", index=False) 
                    excel_writer.close() 
                    print(f"\nExported Excel workbook to: {xlsx_path} (sheets: {_excel_sheets_written + 2})") 
                except Exception as e: 
                    print(f"\n[Excel] Failed to finalize workbook: {e}") 
            _deliver_hook([]) # no pairwise here 
            return 
        if cfg["analysis"] == "Descriptives": 
            try: 
                cl = float(cfg.get("ci_level", "0.95")) 
                if not (0.0 < cl < 1.0): cl = 0.95 
            except Exception: 
                cl = 0.95 
            desc_df = compute_descriptives(data_dict, ci_level=cl) 
            print("\nDescriptives (mean, SD, SE, CI):") 
            print(desc_df.to_string(index=False)) 
            if cfg["export_csv"]: 
                desc_df.to_csv(cfg["export_csv"], index=False) 
                print(f"\nExported descriptives to: {cfg['export_csv']}") 
            _write_xlsx(desc_df, "descriptives") 
            show_descriptives_table(desc_df, title=f"Descriptives (CI level={cl})") 
            if excel_writer is not None: 
                try: 
                    cfg_df = pd.DataFrame(sorted(cfg.items()), columns=["key","value"]) 
                    cfg_df.to_excel(excel_writer, sheet_name="config", index=False) 
                    df_data.to_excel(excel_writer, sheet_name="raw_data", index=False) 
                    excel_writer.close() 
                    print(f"\nExported Excel workbook to: {xlsx_path} (sheets: {_excel_sheets_written + 2})") 
                except Exception as e: 
                    print(f"\n[Excel] Failed to finalize workbook: {e}") 
            _deliver_hook([]) # no pairwise here 
            return 
        if cfg["analysis"] == "ANOVA": 
            group_arrays = [np.array(data_dict[c], dtype=float) for c in categories_all] 
            f_stat, p_val = stats.f_oneway(*group_arrays) 
            print(f"\nGlobal test (One-way ANOVA): F={float(f_stat):.3f}, p={float(p_val):.3e}") 
            if ph == "Tukey HSD": 
                pairwise_results = run_tukey_all_pairs(data_dict, alpha=alpha) 
            elif ph == "Games–Howell": 
                pairwise_results = run_gameshowell_all_pairs(df_data) 
            elif ph in {"vs_ref (Welch)","all_pairs (Welch)"}: 
                if "vs_ref" in ph: 
                    pairwise_results = run_t_ind_vs_ref(data_dict, ref, equal_var=False, correction=correction, exclude=exclude_vs) 
                else: 
                    pairwise_results = run_t_ind_all_pairs(data_dict, equal_var=False, correction=correction) 
            elif ph in {"vs_ref (Student)","all_pairs (Student)"}: 
                if "vs_ref" in ph: 
                    pairwise_results = run_t_ind_vs_ref(data_dict, ref, equal_var=True, correction=correction, exclude=exclude_vs) 
                else: 
                    pairwise_results = run_t_ind_all_pairs(data_dict, equal_var=True, correction=correction) 
        elif cfg["analysis"] == "ANOVA (two-way)": 
            try: 
                anova_tbl, _ = run_two_way_anova(df_data, cfg.get("factor_a",""), cfg.get("factor_b","")) 
                try: 
                    _write_xlsx(anova_tbl.reset_index().rename(columns={"index": "Effect"}), "anova_two_way") 
                except Exception: 
                    pass 
            except Exception as e: 
                print(f"\nTwo-way ANOVA error: {e}") 
        elif cfg["analysis"] == "Kruskal": 
            group_arrays = [np.array(data_dict[c], dtype=float) for c in categories_all] 
            h_stat, p_val = stats.kruskal(*group_arrays) 
            print(f"\nGlobal test (Kruskal–Wallis): H={float(h_stat):.3f}, p={float(p_val):.3e}") 
            if ph == "Dunn's": 
                pairwise_results = run_dunn_all_pairs(df_data, correction=correction) 
            elif ph in {"vs_ref (Mann–Whitney)","all_pairs (Mann–Whitney)"}: 
                if "vs_ref" in ph: 
                    out = [] 
                    for g in categories_all: 
                        if g == ref or (exclude_vs and g == exclude_vs): continue 
                        u_stat, p_val = stats.mannwhitneyu(data_dict[ref], data_dict[g], alternative="two-sided") 
                        out.append({"ref": ref, "group": g, "name": "Mann–Whitney U", "stat": float(u_stat), "p_raw": float(p_val)}) 
                    p_adj = adjust_pvals([r["p_raw"] for r in out], method=correction) 
                    for r, pa in zip(out, p_adj): r["p_adj"] = float(pa) 
                    pairwise_results = out 
                else: 
                    out = [] 
                    for i in range(len(categories_all)): 
                        for j in range(i+1, len(categories_all)): 
                            g1, g2 = categories_all[i], categories_all[j] 
                            u_stat, p_val = stats.mannwhitneyu(data_dict[g1], data_dict[g2], alternative="two-sided") 
                            out.append({"ref": g1, "group": g2, "name": "Mann–Whitney U", "stat": float(u_stat), "p_raw": float(p_val)}) 
                    p_adj = adjust_pvals([r["p_raw"] for r in out], method=correction) 
                    for r, pa in zip(out, p_adj): r["p_adj"] = float(pa) 
                    pairwise_results = out 
        elif cfg["analysis"] == "Mann–Whitney (2 groups)": 
            if len(categories_all) < 2: 
                print("\nMann–Whitney: need at least 2 groups.") 
            else: 
                out = [] 
                if scope == "vs_ref": 
                    for g in categories_all: 
                        if g == ref or (exclude_vs and g == exclude_vs): continue 
                        u_stat, p_val = stats.mannwhitneyu(data_dict[ref], data_dict[g], alternative="two-sided") 
                        out.append({"ref": ref, "group": g, "name": "Mann–Whitney U", "stat": float(u_stat), "p_raw": float(p_val)}) 
                else: 
                    for i in range(len(categories_all)): 
                        for j in range(i+1, len(categories_all)): 
                            g1, g2 = categories_all[i], categories_all[j] 
                            u_stat, p_val = stats.mannwhitneyu(data_dict[g1], data_dict[g2], alternative="two-sided") 
                            out.append({"ref": g1, "group": g2, "name": "Mann–Whitney U", "stat": float(u_stat), "p_raw": float(p_val)}) 
                p_adj = adjust_pvals([r["p_raw"] for r in out], method=correction) 
                for r, pa in zip(out, p_adj): r["p_adj"] = float(pa) 
                pairwise_results = out 
        elif cfg["analysis"] == "t_ind_equal": 
            pairwise_results = (run_t_ind_vs_ref(data_dict, ref, equal_var=True, correction=correction, exclude=exclude_vs) 
                                if scope == "vs_ref" else 
                                run_t_ind_all_pairs(data_dict, equal_var=True, correction=correction)) 
        elif cfg["analysis"] == "t_ind_welch": 
            pairwise_results = (run_t_ind_vs_ref(data_dict, ref, equal_var=False, correction=correction, exclude=exclude_vs) 
                                if scope == "vs_ref" else 
                                run_t_ind_all_pairs(data_dict, equal_var=False, correction=correction)) 
        elif cfg["analysis"] == "t_paired": 
            pairwise_results = run_t_paired(df_data, mode=scope, correction=correction, ref=ref, exclude=exclude_vs) 
        elif cfg["analysis"] == "Wilcoxon (paired)": 
            pairwise_results = run_wilcoxon_paired(df_data, mode=scope, correction=correction, ref=ref, exclude=exclude_vs) 
        elif cfg["analysis"] == "t_one_sample": 
            one = run_t_one_sample(df_data, mu=mu_val) 
            pairwise_results = one 
            single_annos = [r for r in one if r["ref"] == default_ref] 
        elif cfg["analysis"] == "Friedman": 
            try: 
                stat, p, groups = run_friedman(df_data) 
                _write_xlsx(pd.DataFrame([{"chi2_F": float(stat), "p": float(p), "groups": ",".join(map(str, groups))}]), "friedman") 
            except Exception as e: 
                print(f"\nFriedman error: {e}") 
        for r in pairwise_results: 
            if "p_adj" not in r: 
                r["p_adj"] = float(r.get("p_raw", np.nan)) 
        # ---- EXPORTS: RAW + LONG TABLE ---- 
        if cfg["export_csv"] and pairwise_results: 
            pd.DataFrame(pairwise_results).to_csv(cfg["export_csv"], index=False) 
            print(f"\nExported post-hoc results to: {cfg['export_csv']}") 
        if pairwise_results: 
            df_long = build_pairwise_long_table(pairwise_results) 
            _write_xlsx(df_long, "posthoc_long") 
            if cfg["export_csv"]: 
                base, ext = os.path.splitext(cfg["export_csv"]) 
                long_csv_path = f"{base}-long{ext or '.csv'}" 
                df_long.to_csv(long_csv_path, index=False) 
                print(f"\nExported long table to: {long_csv_path}") 
            _write_xlsx(pd.DataFrame(pairwise_results), "posthoc") 
        # Show significance table 
        show_pairwise_long_table_figure(pairwise_results) 
    # ===================== PLOTTING (uses categories_plot, data_plot, df_plot) ===================== 
    # If nothing selected and hide is on: show a blank note figure and exit 
    if len(categories_plot) == 0: 
        fig, ax = plt.subplots(figsize=(6.4, 3.6)) 
        ax.axis("off") 
        ax.text(0.5, 0.5, "No groups selected to plot", ha="center", va="center", fontsize=12) 
        plt.tight_layout() 
        if cfg["save_fig"]: 
            ext = os.path.splitext(cfg["save_fig"])[1].lower() 
            if ext in {".tif", ".tiff"}: 
                fig.savefig(cfg["save_fig"], dpi=300, format="tiff", bbox_inches="tight") 
            else: 
                fig.savefig(cfg["save_fig"], dpi=300, bbox_inches="tight") 
            print(f"\nSaved figure to: {cfg['save_fig']}") 
        plt.show(block=True) 
        if cfg["show_hists"].lower() == "true": 
            print("Histograms skipped: no groups selected.") 
        if excel_writer is not None: 
            try: 
                cfg_df = pd.DataFrame(sorted(cfg.items()), columns=["key","value"]) 
                cfg_df.to_excel(excel_writer, sheet_name="config", index=False) 
                df_data.to_excel(excel_writer, sheet_name="raw_data", index=False) 
                excel_writer.close() 
                print(f"\nExported Excel workbook to: {xlsx_path} (sheets: {_excel_sheets_written + 2})") 
            except Exception as e: 
                print(f"\n[Excel] Failed to finalize workbook: {e}") 
        _deliver_hook(pairwise_results) 
        return 
    _nonempty_vals = [max(vals) for vals in data_plot.values() if len(vals)]
    global_max = max(_nonempty_vals) if _nonempty_vals else 1.0 
    base_gap = base_gap_factor * global_max 
    stack_step= stack_step_factor * global_max 
    line_h = line_height_factor* global_max 
    x = np.arange(len(categories_plot)) 
    means = np.array([np.mean(data_plot[c]) for c in categories_plot], dtype=float) 
    sems = np.array([np.std(data_plot[c], ddof=1)/np.sqrt(len(data_plot[c])) if len(data_plot[c])>1 else 0 for c in categories_plot], dtype=float) 
    bar_tops = np.array([max(data_plot[c]) if len(data_plot[c]) > 0 else (means[i] if len(means)>i else 0) 
                         for i, c in enumerate(categories_plot)], dtype=float) 
    def _nice_number(xv: float) -> float: 
        if xv <= 0: return 1.0 
        exp = np.floor(np.log10(xv)); frac = xv / (10 ** exp) 
        if frac <= 1: nice = 1 
        elif frac <= 2: nice = 2 
        elif frac <= 5: nice = 5 
        else: nice = 10 
        return nice * (10 ** exp) 
    mode = cfg.get("bracket_mode", "Default ref only") 
    selected_csv_pairs = cfg.get("selected_pairs", "").strip() 
    selected_tokens = [s for s in (selected_csv_pairs.split(",") if selected_csv_pairs else []) if s] 
    include_nonsig_flag = (cfg.get("include_nonsig","False").lower() == "true") 
    if not only_plot: 
        if mode == "All significant" or mode == "All (ignore significance)": 
            all_tokens = [] 
            cats_sorted = sorted(categories_plot) 
            for i in range(len(cats_sorted)): 
                for j in range(i+1, len(cats_sorted)): 
                    all_tokens.append(f"{cats_sorted[i]}\n{cats_sorted[j]}") 
            require_sig = (mode == "All significant") 
            bracket_layout, required_ymax, _skipped = compute_brackets_from_selection( 
                categories_plot, pairwise_results, alpha, x, bar_tops, 
                base_gap, stack_step, line_h, all_tokens, require_sig, sig_marker_mode, collision_k, top_margin_factor, 
                data_dict=data_plot 
            ) 
        elif mode in ("Custom…", "Custom"): 
            bracket_layout, required_ymax, _skipped = compute_brackets_from_selection( 
                categories_plot, pairwise_results, alpha, x, bar_tops, 
                base_gap, stack_step, line_h, selected_tokens, not include_nonsig_flag, sig_marker_mode, collision_k, top_margin_factor, 
                data_dict=data_plot 
            ) 
        else: 
            bracket_layout, required_ymax, _skipped = compute_brackets_default_only( 
                categories_plot, pairwise_results, alpha, x, bar_tops, 
                base_gap, stack_step, line_h, default_ref, sig_marker_mode, collision_k, top_margin_factor 
            ) 
    else: 
        bracket_layout, required_ymax = [], max(bar_tops) * 1.05 if len(bar_tops) else 1.0 
    # (removed silent bracket_layout[:20] truncation; significance_selector keeps every bracket)
    if not only_plot and cfg["analysis"] == "t_one_sample" and single_annos: 
        if default_ref in categories_plot: 
            required_ymax = max(required_ymax, bar_tops[categories_plot.index(default_ref)] + base_gap + line_h) 
    tallest = float(np.nanmax(bar_tops)) if len(bar_tops) else 1.0 
    desired_step = max(1.0, tallest / 4.0) 
    step = _nice_number(desired_step) 
    step = max(1, int(round(step))) 
    if tallest > 4 * step: 
        step = max(1, int(_nice_number(tallest / 4.0 * 1.01))) 
    labeled_max = 4 * step 
    ptype = (cfg.get("plot_type") or "Bar + scatter").strip() 
    if y_min_user is not None and y_max_user is not None: 
        y_min = y_min_user 
        y_max = y_max_user 
    else: 
        y_min = 0.0 
        tallest_bar = float(np.nanmax(bar_tops)) if len(bar_tops) else 1.0 
        # When significance brackets exist, expand y_max to accommodate them.
        # Otherwise keep headroom minimal (5%) so there is no large empty band at the top.
        # Brackets are drawn ABOVE the axis in their own space (like Prism),
        # so the data range is never stretched to make room for them.
        try:
            _err_top = float(np.nanmax(means + np.nan_to_num(sems))) if len(means) else tallest_bar
        except Exception:
            _err_top = tallest_bar
        y_max = max(tallest_bar, _err_top) * 1.05
    legend_plot_types = {
        "Mean ± CI", "Line ± CI", "Area (quartiles stacked)",
        "Lines (series)", "Areas (series)", "Regression (series)",
        "Exponential regression (series)", "Regression (global)",
        "Exponential regression (global)"
    }
    # Prism-proportioned graph: fixed physical size per column, so the
    # graph keeps the same shape on screen and in the exported file.
    # Keep the data part of the y-axis ~2.5 in tall (Prism default); the
    # bracket space above it is added on top instead of squashing the data.
    # Fixed physical axes size (Prism keeps axis lengths constant; the page
    # grows around them for labels, legends and significance brackets).
    _cat_types = {"Bar + scatter", "Boxplot", "Violin", "Strip", "Mean \u00b1 CI"}
    _AX_H = PRISM_AXIS_H_IN
    if ptype == "Pie chart":
        _AX_W = _AX_H
    elif ptype in _cat_types:
        _AX_W = max(1.0, PRISM_COL_W_IN * (len(categories_plot) + 0.4))
    else:
        _AX_W = max(2.6, PRISM_COL_W_IN * len(categories_plot))
    width_in, height_in = _AX_W + 1.6, _AX_H + 1.4   # provisional; final size set at the end
    cross_graph = (cfg.get("cross_graph_brackets","False").lower() == "true") 
    if cross_graph: 
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(width_in*2, height_in)) 
        draw_cross_graph_bracket(fig, ax1, ax2, 0, 0, y_max*0.9, "p<0.05") 
    else: 
        fig, ax = plt.subplots(figsize=(width_in, height_in)) 
    plt.ion() 
    fig._prism_fit = True
    series_factor = cfg.get("series_factor","").strip() 
    x_col = cfg.get("x_col","").strip() 
    series_means = None 
    series_colors = None 
    x_vec = None 
    if ptype in {"Lines (series)","Areas (series)","Regression (series)","Exponential regression (series)","Regression (global)","Exponential regression (global)"}: 
        x_vec = build_group_x(categories_plot, df_plot, x_col if x_col else None) 
        if ptype in {"Lines (series)","Areas (series)","Regression (series)","Exponential regression (series)"}: 
            series_means = build_series_means(categories_plot, df_plot, series_factor if series_factor else None) 
            series_sems = build_series_sems(categories_plot, df_plot, series_factor if series_factor else None)
            series_levels_list = list(series_means.keys())
            saved_series_colors = {}
            try:
                saved_series_colors = json.loads(cfg.get("series_colors_json", "{}")) or {}
            except Exception:
                saved_series_colors = {}
            base_series_colors = {k: v for k, v in colors_cat.items() if k in series_levels_list}
            base_series_colors.update({k: v for k, v in saved_series_colors.items() if k in series_levels_list})
            series_colors = ensure_colors_for_keys(series_levels_list, base_series_colors)
    if ptype == "Strip": 
        plot_strip(ax, categories_plot, data_plot, colors_cat) 
    elif ptype == "Mean ± CI": 
        n_vec = np.array([len(data_plot[c]) for c in categories_plot], dtype=float) 
        df_vec = np.maximum(n_vec - 1, 1) 
        tcrit = stats.t.ppf(1 - 0.05/2, df=df_vec) 
        ci_half = sems * tcrit 
        plot_mean_ci(ax, categories_plot, means, ci_half, colors_cat, bar=False, line=False, ci_label="95% CI") 
    elif ptype == "Line ± CI": 
        n_vec = np.array([len(data_plot[c]) for c in categories_plot], dtype=float) 
        df_vec = np.maximum(n_vec - 1, 1) 
        tcrit = stats.t.ppf(1 - 0.05/2, df=df_vec) 
        ci_half = sems * tcrit 
        plot_mean_ci(ax, categories_plot, means, ci_half, colors_cat, bar=False, line=True, ci_label="95% CI") 
    elif ptype == "Line (means)": 
        plot_line_means(ax, categories_plot, means) 
    elif ptype == "Boxplot": 
        plot_box(ax, categories_plot, data_plot, colors_cat) 
    elif ptype == "Violin": 
        plot_violin(ax, categories_plot, data_plot, colors_cat) 
    elif ptype == "Area (quartiles stacked)": 
        plot_area_quartiles(ax, categories_plot, data_plot) 
    elif ptype == "Lines (series)": 
        plot_multi_lines(
            ax, x_vec, categories_plot, series_means, series_colors,
            series_sems=series_sems,
            point_colors=POINT_COLORS,
            error_colors=ERROR_COLORS,
            x_axis_label=cfg.get("x_label", ""),
            xtick_fontsize=_xtk_fs,
            ytick_fontsize=_ytk_fs
        ) 
    elif ptype == "Areas (series)": 
        plot_multi_areas(ax, x_vec, categories_plot, series_means, series_colors) 
    elif ptype == "Regression (series)": 
        run_and_plot_regressions(ax, x_vec, categories_plot, series_means, series_colors) 
    elif ptype == "Regression (global)": 
        y_means_global = np.array([df_plot[df_plot["group"] == g]["value"].mean() for g in categories_plot], dtype=float) 
        run_and_plot_regression_global(ax, x_vec, categories_plot, y_means_global, color="#2F3B52") 
    elif ptype == "Pie chart": 
        plot_pie(ax, categories_plot, data_plot, colors_cat, value_mode="sum") 
    elif ptype == "Exponential regression (series)": 
        x_vec = build_group_x(categories_plot, df_plot, x_col if x_col else None) 
        series_means = build_series_means( 
            categories_plot, 
            df_plot, 
            series_factor if series_factor else None 
        ) 
        series_levels_list = list(series_means.keys())
        if not series_colors:
            series_colors = ensure_colors_for_keys(series_levels_list, {})
        run_and_plot_exponential_regressions_series( 
            ax, 
            x_vec, 
            categories_plot, 
            series_means, 
            series_colors 
        ) 
    elif ptype == "Exponential regression (global)": 
        x_vec = build_group_x(categories_plot, df_plot, x_col if x_col else None) 
        y_means = np.array( 
            [df_plot[df_plot["group"] == g]["value"].mean() for g in categories_plot], 
            dtype=float 
        ) 
        run_and_plot_exponential_regression_global(ax, x_vec, y_means) 
    elif ptype == "Kaplan–Meier survival": 
        # Requires df_plot to contain 'time' and 'event' 
        plot_kaplan_meier(ax, df_plot) 
    else: 
        # Bar + scatter, GraphPad Prism style:
        # pastel column with a black outline, every replicate as a
        # black-edged dot spread like a beeswarm, black mean ± SEM on top.
        bar_width = 0.62
        _lw = _parse_lw_early(cfg, PRISM_LW)
        _ax_w_in, _ax_h_in = _AX_W, _AX_H
        _xrange = (len(categories_plot) - 1) + bar_width + 0.5
        _yrange = max(1e-12, float(y_max - y_min))
        _dot_s = 30.0
        _dot_d_in = (np.sqrt(_dot_s) + 1.2) / 72.0
        _dot_w = _dot_d_in * _xrange / _ax_w_in
        _dot_h = _dot_d_in * _yrange / _ax_h_in
        _pts_per_x = 72.0 * _ax_w_in / _xrange
        for i, cat in enumerate(categories_plot): 
            _base = colors_cat.get(cat, "#999999")
            _hatch = clean_hatch(HATCHES.get(cat, ""))
            _edge, _blw = bar_outline(EDGE_COLORS.get(cat) or PRISM_INK, _lw, cat)
            ax.bar(x[i], means[i], width=bar_width, color=prism_fill(_base),
                   edgecolor=_edge, linewidth=_blw,
                   hatch=_hatch, zorder=1)
        for i, cat in enumerate(categories_plot): 
            yvals = np.array(data_plot[cat], dtype=float) 
            yvals = yvals[np.isfinite(yvals)]
            if yvals.size == 0:
                continue
            offs = prism_swarm_offsets(yvals, _dot_w, _dot_h, bar_width * 0.40)
            pc = POINT_COLORS.get(cat, colors_cat.get(cat, "#999999"))
            _pe, _pw = point_outline(PRISM_INK, 0.8, cat)
            ax.scatter(x[i] + offs, yvals, s=_dot_s, color=pc,
                       edgecolors=_pe, linewidths=_pw, alpha=1.0,
                       zorder=3, clip_on=False)
        for _i, _cat in enumerate(categories_plot):
            if not np.isfinite(sems[_i]):
                continue
            # Mean line across the column, then the SEM whiskers
            _half = bar_width * 0.30
            _ec = ERROR_COLORS.get(_cat, PRISM_INK)
            ax.errorbar(x[_i], means[_i], yerr=sems[_i], fmt="none",
                        ecolor=_ec, elinewidth=_lw,
                        capsize=max(3.0, bar_width * 0.18 * _pts_per_x),
                        capthick=_lw, zorder=4, clip_on=False)
        prism_xticklabels(ax, categories_plot, x, fontsize=_xtk_fs,
                          col_width_in=_ax_w_in / max(1, len(categories_plot)))
        _set_hardcoded_bar_gap(ax, x, bar_width)
    if ptype == "Pie chart": 
        ax.set_ylabel("") 
    else: 
        ax.set_ylabel(y_axis_label, fontsize=_yls_fs, labelpad=_ylabel_pad) 
    if not ptype.startswith("Regression") and ptype != "Pie chart": 
        ax.set_ylim(y_min, y_max) 
    tick_val = cfg.get("tick", "auto") 
    def _rebuild_y_ticks(y_min, y_max, tick_val, fallback_step): 
        import math 
        s = str(tick_val).strip().lower() if tick_val is not None else 'auto' 
        step = None 
        if s != 'auto': 
            try: 
                step = float(s) 
            except Exception: 
                step = None 
        # AUTO: pick a "nice" step so ticks land on round numbers
        if step is None or not np.isfinite(step) or step <= 0: 
            rng = float(y_max - y_min) 
            if not np.isfinite(rng) or rng <= 0: 
                return np.asarray([y_min, y_max], dtype=float), None 
            target_ticks = 6 
            raw_step = rng / target_ticks 
            exp = math.floor(math.log10(raw_step)) 
            base = raw_step / (10 ** exp) 
            nice_mult = 10 
            for nice in (1, 2, 2.5, 5, 10): 
                if base <= nice: 
                    nice_mult = nice 
                    break 
            step = nice_mult * (10 ** exp) 
        k = math.floor((y_min + 1e-12) / step) 
        start = k * step 
        n_max = int(math.ceil((y_max - start) / step)) + 1 
        ticks = start + step * np.arange(n_max) 
        eps = step * 1e-6 
        ticks = ticks[(ticks >= y_min - eps) & (ticks <= y_max + eps)] 
        ticks = np.round(ticks, 10) 
        if abs(step - round(step)) < 1e-9: 
            decimals = 0 
        else: 
            decimals = max(0, -int(math.floor(math.log10(step)))) 
        return ticks, decimals 
    if ptype != "Pie chart": 
        # Build y-ticks against the DATA range only, so the axis/ticks stop
        # near the tallest bar. y_max may be larger (to leave room for the
        # significance brackets above), but ticks and the spine will not
        # extend into that bracket space.
        if y_min_user is not None and y_max_user is not None:
            _ytick_hi = y_max
        else:
            _tallest_bar_val = float(np.nanmax(bar_tops)) if len(bar_tops) else 1.0
            _ytick_hi = _tallest_bar_val * 1.05
        ticks, decimals = _rebuild_y_ticks(y_min, _ytick_hi, tick_val, step) 
        # Prism auto-range: the Y axis always ends ON a tick that is at or
        # above the highest data point (bar, dot or error bar), so no column
        # sticks out above the end of the axis.
        if (y_min_user is None or y_max_user is None) and len(ticks) >= 2 and ptype in _cat_types:
            try:
                _data_top = float(np.nanmax(np.concatenate([
                    np.atleast_1d(np.asarray(bar_tops, dtype=float)),
                    np.atleast_1d(np.asarray(means, dtype=float) + np.nan_to_num(np.asarray(sems, dtype=float)))])))
                _tstep = float(ticks[1] - ticks[0])
                if np.isfinite(_data_top) and _tstep > 0:
                    while ticks[-1] < _data_top - 1e-12:
                        ticks = np.append(ticks, np.round(ticks[-1] + _tstep, 10))
                    y_max = float(ticks[-1])
                    ax.set_ylim(y_min, y_max)
            except Exception:
                pass
        if len(ticks) >= 2 and not ptype.startswith("Regression"): 
            ax.set_ylim(y_min, y_max) 
        ax.set_yticks(ticks) 
        try:
            ax.spines["left"].set_bounds(float(ticks[0]), float(ticks[-1]))
        except Exception:
            pass
        # Stash the mid-fraction of the visible spine so we can vertically
        # center the y-label AFTER tight_layout (so its horizontal position
        # is chosen automatically by matplotlib and never collides with the
        # tick numbers, however wide they are).
        try:
            _sp_lo, _sp_hi = float(ticks[0]), float(ticks[-1])
            _yrng = float(y_max - y_min)
            _ylabel_mid_frac = (
                ((_sp_lo + _sp_hi) / 2.0 - y_min) / _yrng if _yrng > 0 else 0.5
            )
        except Exception:
            _ylabel_mid_frac = None
        ax.tick_params(axis="y", labelsize=_ytk_fs) 
        ax.tick_params(axis="x", labelsize=_xtk_fs) 
        try: 
            ax.xaxis.label.set_fontsize(_xls_fs) 
        except Exception: 
            pass 
        if decimals is None: 
            formatter = ScalarFormatter(useMathText=True) 
            formatter.set_scientific(False) 
            formatter.set_useOffset(False) 
            ax.yaxis.set_major_formatter(formatter) 
        else: 
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _ : f"{v:.{decimals}f}")) 
    def _parse_lw(val, default=1.0):
        try:
            if val is None:
                return default
            s = str(val).strip()
            if not s:
                return default
            v = float(s)
            return v if v > 0 else default
        except Exception:
            return default

    _shared_lw = cfg.get("axis_linewidth") or cfg.get("axis_lw")
    _raw_y = cfg.get("y_axis_linewidth") or cfg.get("y_axis_lw") or cfg.get("y_linewidth") or _shared_lw
    _raw_x = cfg.get("x_axis_linewidth") or cfg.get("x_axis_lw") or cfg.get("x_linewidth") or _shared_lw
    if _raw_y and not _raw_x:
        _raw_x = _raw_y
    elif _raw_x and not _raw_y:
        _raw_y = _raw_x
    _y_lw = _parse_lw(_raw_y, PRISM_LW)
    _x_lw = _parse_lw(_raw_x, PRISM_LW)

    ax._has_custom_linewidth = True
    ax.spines["left"].set_linewidth(_y_lw)
    ax.spines["bottom"].set_linewidth(_x_lw)
    ax.tick_params(axis="y", which="major", width=_y_lw, length=PRISM_TICK_LEN)
    ax.tick_params(axis="x", which="major", width=_x_lw, length=PRISM_TICK_LEN)
    # If 0 is in the x-axis for continuous/line/series/regression plots,
    # align 0 directly under the vertical y-axis spine
    bar_types = {"Bar + scatter", "Boxplot", "Violin", "Strip", "Pie chart", "Mean ± CI"}
    if ptype not in bar_types and not ptype.startswith("Bar"):
        xticks = ax.get_xticks()
        has_zero = any(np.isclose(t, 0.0, atol=1e-6) for t in xticks)
        if not has_zero and len(categories_plot) > 0:
            fc = str(categories_plot[0]).strip().lower()
            if fc == "0" or (fc.startswith("0") and (len(fc) == 1 or not fc[1].isdigit())):
                has_zero = True
        if has_zero:
            min_x = min(xticks) if len(xticks) else 0.0
            if min_x >= -1e-6:
                ax.set_xlim(left=0.0)
    if ptype != "Pie chart": 
        _bstyle = (cfg.get("bracket_style") or "ticks").strip().lower()
        _bstyle = {"full": "ticks", "top": "line", "top_ticks": "ticks"}.get(_bstyle, _bstyle)
        try:
            _blw = float(cfg.get("bracket_lw") or _y_lw)
        except Exception:
            _blw = _y_lw
        # Highest thing drawn in each column: replicates or mean + error bar
        try:
            _col_tops = np.maximum(np.nan_to_num(bar_tops, nan=0.0),
                                   np.nan_to_num(means + np.nan_to_num(sems), nan=0.0))
        except Exception:
            _col_tops = np.asarray(bar_tops, dtype=float)
        _ylo, _yhi = ax.get_ylim()
        # The old data-unit spacing factors still work, as multipliers on
        # the Prism defaults (1.0 = the UI default values).
        _gm = (base_gap_factor / 0.06) if base_gap_factor > 0 else 1.0
        _sm = (stack_step_factor / 0.10) if stack_step_factor > 0 else 1.0
        _lm = (line_height_factor / 0.025) if line_height_factor > 0 else 1.0
        _placed = prism_layout_brackets(
            bracket_layout, _col_tops, _AX_H, _ylo, _yhi, _sig_fs,
            [b["text"] for b in bracket_layout],
            gap_mult=_gm, step_mult=_sm, leg_mult=_lm)
        for b in _placed:
            _x1, _x2, _yl, _leg = b["x1"], b["x2"], b["y_line"], b["leg"]
            if _bstyle == "line":
                _bxs, _bys = [_x1, _x2], [_yl, _yl]
            elif _bstyle == "ticks_long":
                def _foot(xi):
                    try:
                        return _col_tops[int(round(xi))] + PRISM_BRACKET_GAP_PT * b["dpp"]
                    except Exception:
                        return _yl - _leg
                _bxs = [_x1, _x1, _x2, _x2]
                _bys = [min(_foot(_x1), _yl - _leg), _yl, _yl, min(_foot(_x2), _yl - _leg)]
            else:
                _bxs, _bys = [_x1, _x1, _x2, _x2], [_yl - _leg, _yl, _yl, _yl - _leg]
            ax.plot(_bxs, _bys, c="black", lw=_blw, clip_on=False, zorder=4,
                    solid_capstyle="butt", solid_joinstyle="miter")
            _is_stars = set(str(b["text"])) <= {"*"}
            ax.annotate(
                b["text"], ((_x1 + _x2) / 2, _yl),
                xytext=(0, -2.5 if _is_stars else 1.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=(_sig_fs + 2 if _is_stars else _sig_fs),
                fontweight="bold", color="black", annotation_clip=False, zorder=4
            )
    if (not only_plot and cfg["analysis"] == "t_one_sample" and single_annos and ptype != "Pie chart"): 
        if default_ref in categories_plot: 
            xi = categories_plot.index(default_ref); y_top = bar_tops[xi] + base_gap 
            for r in single_annos: 
                ax.text( 
                    x[xi], y_top + line_h, format_sig_marker(r["p_adj"], sig_marker_mode), 
                    ha="center", va="bottom", fontsize=_sig_fs, color="black", clip_on=False, zorder=4 
                ) 
    if ptype in legend_plot_types:
        handles, labels = ax.get_legend_handles_labels()
        unique = {}
        for handle, label in zip(handles, labels):
            if label and not label.startswith("_") and label not in unique:
                unique[label] = handle
        if unique:
            ax.legend(list(unique.values()), list(unique.keys()), frameon=False,
                      loc="center left", bbox_to_anchor=(1.02, 0.5),
                      fontsize=9, handletextpad=0.5, borderaxespad=0.0)
    ax.set_title("", fontsize=10, pad=10) 
    # Prism geometry: exact axis lengths, page sized around everything
    # (labels, legend, brackets). Screen and exported file match exactly.
    try:
        prism_fix_axes_size(fig, ax, _AX_W, _AX_H)
    except Exception:
        fig.tight_layout(pad=0.5)
    if cfg["save_fig"]: 
        ext = os.path.splitext(cfg["save_fig"])[1].lower() 
        if ext in {".tif", ".tiff"}: 
            fig.savefig(cfg["save_fig"], dpi=300, format="tiff", bbox_inches="tight", pad_inches=0.04) 
        else: 
            fig.savefig(cfg["save_fig"], dpi=300, bbox_inches="tight", pad_inches=0.04) 
        print(f"\nSaved figure to: {cfg['save_fig']}") 
    plt.show(block=True) 
    if cfg["show_hists"].lower() == "true": 
        bins_spec = cfg["hist_bins"] 
        try: 
            max_h = int(float(cfg["hist_max"])) 
            max_h = min(30, max(1, max_h)) 
        except: max_h = 30 
        plot_histograms_panel(categories=categories_plot, data=data_plot, colors=colors_cat, max_groups=max_h, 
                              bins_spec=bins_spec, title=f"Histograms per group (max {max_h}, bins={bins_spec})") 
        plt.ion(); plt.show(block=True) 
    if excel_writer is not None: 
        try: 
            cfg_df = pd.DataFrame(sorted(cfg.items()), columns=["key","value"]) 
            cfg_df.to_excel(excel_writer, sheet_name="config", index=False) 
            df_data.to_excel(excel_writer, sheet_name="raw_data", index=False) 
            excel_writer.close() 
            print(f"\nExported Excel workbook to: {xlsx_path} (sheets: {_excel_sheets_written + 2})") 
        except Exception as e: 
            print(f"\n[Excel] Failed to finalize workbook: {e}") 
    _deliver_hook(pairwise_results) 
# ---------------------------------------------------------------------
# GUI (SCROLLABLE START MENU ADDED) 

# =====================================================================
#  Integrated spreadsheet editor (merged from spreadsheet_editor.py)
#  - SpreadsheetFrame: embeds directly in the main GUI (no popup)
#  - Browse Excel/CSV button loads the file straight into the grid
#  - Every edit is pushed live (after a short pause) into data_dict /
#    df_data / categories via the on_change callback and the plot redraws.
# =====================================================================
def _sse_to_float(s: str):
    s = (s or "").strip().replace(",", ".")
    if s == "" or s.lower() in {"nan", "na", "n/a", "-"}:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _sse_fmt(v):
    try:
        f = float(v)
        if f.is_integer():
            return str(int(f))
        return f"{f:g}"
    except Exception:
        return str(v)


def _prepare_tidy_series_data(raw_df):
    """Recognize a long/tidy time-course table and normalize it for series plots.

    Expected shape: one row per measurement, with columns for time, condition,
    measurement, and optionally replicate/subject metadata.
    """
    import re

    if raw_df is None or raw_df.empty or len(raw_df.columns) < 3:
        return None
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        return None

    def name_score(name, patterns):
        low = name.lower().replace("_", " ").replace("-", " ")
        return max((score for pattern, score in patterns if re.search(pattern, low)), default=0)

    time_patterns = [
        (r'\btime\b|time\s*point|elapsed', 6),
        (r'\bhours?\b|\bhrs?\b|\bday\b|\bdays\b|\bweek\b|\bweeks\b', 4),
    ]
    condition_patterns = [
        (r'\bcondition\b|\btreatment\b|\bgroup\b', 6),
        (r'\bcompound\b|\bdose\b|\barm\b|\bcohort\b|\bcell\s*line\b', 4),
    ]
    metric_patterns = [
        (r'\bsignal\b|\bmeasurement\b|\bresponse\b|\bvalue\b|\bmeasure\b', 6),
        (r'\bintensity\b|\bfluorescence\b|\babsorbance\b|\bexpression\b|\bratio\b|\bnormalized\b|\bpla\b|\bod\b', 4),
    ]
    id_pattern = re.compile(r'\breplicate\b|\brep\b|\bsubject\b|\bsample\s*id\b|\brecord\s*id\b|\bindex\b|\bserial\b', re.I)

    parsed_numeric = {}
    for col in df.columns:
        raw = df[col]
        numeric = pd.to_numeric(raw, errors="coerce")
        if numeric.notna().sum() >= max(2, int(0.75 * raw.notna().sum())):
            parsed_numeric[col] = numeric
            continue
        # Also accept readable time values such as "0h", "24 h", or "Day 2".
        if name_score(col, time_patterns):
            extracted = raw.astype(str).str.extract(r'([-+]?\d+(?:[.,]\d+)?)', expand=False)
            extracted = pd.to_numeric(extracted.str.replace(',', '.', regex=False), errors="coerce")
            if extracted.notna().sum() >= max(2, int(0.75 * raw.notna().sum())):
                parsed_numeric[col] = extracted

    time_candidates = []
    for col in df.columns:
        vals = parsed_numeric.get(col)
        if vals is None or name_score(col, time_patterns) == 0:
            continue
        unique_n = vals.dropna().nunique()
        if unique_n >= 2:
            time_candidates.append((name_score(col, time_patterns), unique_n, col))
    if not time_candidates:
        return None
    time_col = max(time_candidates, key=lambda item: (item[0], item[1]))[2]
    time_values = parsed_numeric[time_col]

    condition_candidates = []
    for col in df.columns:
        if col == time_col or id_pattern.search(col):
            continue
        values = df[col].dropna()
        if values.nunique() < 2 or pd.api.types.is_numeric_dtype(values):
            continue
        score = name_score(col, condition_patterns)
        if score:
            condition_candidates.append((score, values.nunique(), col))
    if not condition_candidates:
        # Fall back to a categorical column with repeated levels, excluding
        # obvious sample/replicate identifiers.
        for col in df.columns:
            if col == time_col or id_pattern.search(col):
                continue
            values = df[col].dropna()
            if values.nunique() >= 2 and not pd.api.types.is_numeric_dtype(values):
                condition_candidates.append((0, values.nunique(), col))
    if not condition_candidates:
        return None
    condition_col = max(condition_candidates, key=lambda item: (item[0], -item[1], item[2]))[2]

    metric_candidates = []
    for col, vals in parsed_numeric.items():
        if col == time_col or id_pattern.search(col):
            continue
        valid = vals.dropna()
        if len(valid) < 2 or valid.nunique() < 2:
            continue
        metric_candidates.append((name_score(col, metric_patterns), len(valid), col))
    if not metric_candidates:
        return None
    metric_col = max(metric_candidates, key=lambda item: (item[0], item[1]))[2]

    # Require multiple times and conditions, plus enough usable measurements
    # to avoid mistaking an ordinary two-column group/value table for a series.
    usable = df[time_col].notna() & df[condition_col].notna() & parsed_numeric[metric_col].notna()
    if usable.sum() < 4 or time_values[usable].nunique() < 2 or df.loc[usable, condition_col].nunique() < 2:
        return None

    time_name = time_col.lower()
    if re.search(r'(?:^|[ _])h(?:$|[ _])|hour|(?:^|[ _])hr(?:$|[ _])', time_name):
        unit = "h"
        x_label = "Time (h)"
    elif re.search(r'day', time_name):
        unit = "d"
        x_label = "Time (days)"
    elif re.search(r'week', time_name):
        unit = "w"
        x_label = "Time (weeks)"
    else:
        unit = ""
        x_label = time_col.replace("_", " ")

    # Use readable, stable labels on the x axis while retaining the actual
    # numeric x positions for correctly spaced time points.
    labels_by_value = {}
    for idx in df.index[usable]:
        number = float(time_values.loc[idx])
        source_text = str(df.at[idx, time_col]).strip()
        if re.search(r'\d\s*(?:h|hr|hrs|hour|hours)\b', source_text, re.I):
            label = re.sub(r'\s+', '', source_text)
        elif re.search(r'\d\s*(?:d|day|days)\b', source_text, re.I):
            label = re.sub(r'\s+', '', source_text)
        else:
            n_text = str(int(number)) if number.is_integer() else f"{number:g}"
            label = f"{n_text}{unit}" if unit else n_text
        labels_by_value[number] = label

    ordered_times = sorted(labels_by_value)
    label_for_value = {value: labels_by_value[value] for value in ordered_times}
    normalized = df.loc[usable].copy()
    normalized["group"] = time_values.loc[usable].map(label_for_value).astype(str)
    normalized["value"] = parsed_numeric[metric_col].loc[usable].astype(float)
    normalized["__series_time_numeric"] = time_values.loc[usable].astype(float)
    normalized[condition_col] = normalized[condition_col].astype(str)
    groups = {}
    for value in ordered_times:
        label = label_for_value[value]
        vals = normalized.loc[normalized["group"] == label, "value"].astype(float).tolist()
        if vals:
            groups[label] = vals
    if len(groups) < 2:
        return None
    return groups, normalized, {
        "time_col": time_col,
        "x_col": "__series_time_numeric",
        "series_col": condition_col,
        "metric_col": metric_col,
        "x_label": x_label,
    }


class SpreadsheetFrame(ttk.Frame):
    """GraphPad-style editable grid, embedded inside any parent frame.

    The whole grid is drawn on ONE canvas, with a single text box that moves to
    the cell you are editing. Earlier versions used one Entry widget per cell
    (hundreds of them), which made switching to the Data tab and between
    projects slow; a canvas draws the same grid in a few milliseconds.

    Edits are live: every change is picked up after a short pause
    (LIVE_DELAY_MS) and handed to ``on_change``. Only columns with a title are
    data; empty, untitled columns just fill the view.
    """
    DEFAULT_ROWS = 25
    DEFAULT_COLS = 4
    COL_W = 108          # minimum column width (px)
    ROWNUM_W = 48
    LETTER_H = 22
    NAME_H = 34
    ROW_H = 26
    LIVE_DELAY_MS = 300

    # --- calm light palette (matches the app's lavender theme) ---
    GRID_LINE = C["border"]
    HDR_BG = C["panel2"]          # column letters
    HDR_FG = C["muted"]
    NAME_BG = "#FFFFFF"           # title row
    NAME_FG = C["fg"]
    ROW_BG = C["panel2"]          # row numbers
    ROW_FG = C["muted"]
    CELL_BG = "#FFFFFF"
    ZEBRA_BG = "#FAFAFD"
    CELL_FG = C["fg"]
    SEL_HDR_BG = C["accent"]
    SEL_HDR_FG = C["accent_fg"]
    SEL_CELL_BG = C["accent_soft"]
    BAD_BG = "#FDEEEE"            # text that is not a number / data without a title
    BAD_FG = "#B4232C"
    OK_DOT = "#3FA76B"
    BUSY_DOT = "#D9A23B"
    WARN_DOT = "#D45B5B"

    def __init__(self, master, on_apply=None, on_change=None, **kw):
        super().__init__(master, **kw)
        self.on_apply = on_apply
        self.on_change = on_change
        self._headers: List[str] = []
        self._cells: List[List[str]] = []
        self._col_w: List[int] = []
        self._x: List[int] = [self.ROWNUM_W]
        self._sel_cols = set()
        self._sel_rows = set()
        self._sel_anchor_col = None
        self._sel_anchor_row = None
        self._bad_cells = set()
        self._untitled_cols = set()
        self._mode = "groups"
        self._live_job = None
        self._fill_job = None
        self._last_sig = None
        self._active = None           # (row, col); row -1 = title row
        self._edit_guard = False
        self._layout_dirty = False
        self._ids_cell = {}           # (r, c) -> (rect, text)
        self._ids_letter = []         # c -> (rect, text)
        self._ids_row = []            # r -> (rect, text)
        fam = _family()
        self._f_cell = tkfont.Font(family=fam, size=10)
        self._f_name = tkfont.Font(family=fam, size=10, weight="bold")
        self._f_small = tkfont.Font(family=fam, size=8)
        self._build_toolbar()
        self._build_footer()
        self._build_grid_area()
        self._init_blank(self.DEFAULT_ROWS, self.DEFAULT_COLS)
        self.bind_all("<Delete>", self._on_delete_key)
        self.bind_all("<Control-c>", self._on_copy_key)
        self.bind_all("<Command-c>", self._on_copy_key)

    # ------------------------------------------------------------ layout
    def _build_toolbar(self):
        bar = tk.Frame(self, bg=C["card"], padx=4, pady=6)
        bar.pack(fill="x")
        for text, cmd in (("Add row", self.add_row), ("Add column", self.add_column),
                          ("Export\u2026", self.export_file), ("Clear", self.clear_all)):
            ttk.Button(bar, text=text, command=cmd, takefocus=False).pack(side="left", padx=(0, 6))
        self._status_var = tk.StringVar(value="Type in any cell \u2014 the plot updates on its own.")
        tk.Label(bar, textvariable=self._status_var, bg=C["card"], fg=C["muted"],
                 font=(_family(), 9)).pack(side="right", padx=(4, 2))
        self._dot = tk.Label(bar, text="\u25cf", bg=C["card"], fg=self.OK_DOT, font=(_family(), 9))
        self._dot.pack(side="right")

    def _build_footer(self):
        foot = tk.Frame(self, bg=C["card"], padx=4, pady=6)
        foot.pack(side="bottom", fill="x")
        tk.Label(foot, bg=C["card"], fg=C["muted"], font=self._f_small, anchor="w",
                 text="Enter / Tab / arrows move between cells  \u00b7  click a column letter or row number to select "
                      "(Shift = range, Ctrl/Cmd = add)  \u00b7  Delete clears  \u00b7  Ctrl/Cmd+V pastes from Excel  "
                      "\u00b7  right-click to insert or delete").pack(side="left")

    def _build_grid_area(self):
        wrap = tk.Frame(self, bg=C["card"], padx=4)
        wrap.pack(fill="both", expand=True)
        cv = self._canvas = tk.Canvas(wrap, highlightthickness=0, borderwidth=0,
                                      background=C["card"], height=260,
                                      yscrollincrement=self.ROW_H, xscrollincrement=20)
        vbar = ttk.Scrollbar(wrap, orient="vertical", command=cv.yview)
        hbar = ttk.Scrollbar(wrap, orient="horizontal", command=cv.xview)
        cv.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        cv.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="we")
        wrap.grid_rowconfigure(0, weight=1)
        wrap.grid_columnconfigure(0, weight=1)

        # One text box, moved to whichever cell is being edited.
        self._edit_var = tk.StringVar()
        self._edit_var.trace_add("write", self._on_edit_var)
        ed = self._editor = tk.Entry(cv, textvariable=self._edit_var, relief="flat", bd=0,
                                     font=self._f_cell, bg="#FFFFFF", fg=self.CELL_FG,
                                     insertbackground=self.CELL_FG, insertwidth=1,
                                     selectbackground=self.SEL_CELL_BG, selectforeground=self.CELL_FG,
                                     highlightthickness=2, highlightcolor=C["accent"],
                                     highlightbackground=C["accent"])
        self._editor_win = cv.create_window(0, 0, anchor="nw", window=ed, state="hidden", tags="editor")

        cv.bind("<Configure>", self._on_canvas_resize, add="+")
        cv.bind("<Button-1>", self._on_click)
        cv.bind("<Button-3>", self._on_right_click)
        cv.bind("<Button-2>", self._on_right_click)
        for w in (cv, ed):
            w.bind("<MouseWheel>", self._on_wheel)
            w.bind("<Shift-MouseWheel>", self._on_wheel_x)
            w.bind("<Button-4>", lambda e: self._scroll(-1))
            w.bind("<Button-5>", lambda e: self._scroll(1))
        ed.bind("<Up>", lambda e: self._step(-1, 0))
        ed.bind("<Down>", lambda e: self._step(1, 0))
        ed.bind("<Return>", lambda e: self._step(1, 0, grow=True))
        ed.bind("<KP_Enter>", lambda e: self._step(1, 0, grow=True))
        ed.bind("<Shift-Return>", lambda e: self._step(-1, 0))
        ed.bind("<Tab>", lambda e: self._step(0, 1, grow=True))
        ed.bind("<Shift-Tab>", lambda e: self._step(0, -1))
        ed.bind("<ISO_Left_Tab>", lambda e: self._step(0, -1))
        ed.bind("<Left>", self._maybe_left)
        ed.bind("<Right>", self._maybe_right)
        ed.bind("<Control-v>", self._on_paste_event)
        ed.bind("<Command-v>", self._on_paste_event)
        ed.bind("<Escape>", lambda e: (self._clear_selection(), self._apply_selection_styles()))
        ed.bind("<Button-3>", self._on_editor_menu)
        ed.bind("<Button-2>", self._on_editor_menu)

    # --- scrolling
    def _scroll(self, n):
        self._canvas.yview_scroll(n, "units")
        return "break"

    def _on_wheel(self, event):
        step = -1 if event.delta > 0 else 1
        if abs(event.delta) >= 120:
            step = int(-event.delta / 120)
        self._canvas.yview_scroll(step, "units")
        return "break"

    def _on_wheel_x(self, event):
        self._canvas.xview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    # ------------------------------------------------------------ geometry
    def _row_y(self, r):
        if r < 0:
            return self.LETTER_H
        return self.LETTER_H + self.NAME_H + r * self.ROW_H

    def _cell_box(self, r, c):
        x0 = self._x[c]
        x1 = x0 + self._col_w[c]
        y0 = self._row_y(r)
        y1 = y0 + (self.NAME_H if r < 0 else self.ROW_H)
        return x0, y0, x1, y1

    def _hit(self, x, y):
        import bisect
        nr, nc = len(self._cells), len(self._headers)
        if x >= self._x[-1] or y >= self._row_y(nr):
            return None
        c = None if x < self.ROWNUM_W else bisect.bisect_right(self._x, x) - 1
        if y < self.LETTER_H:
            return ("corner",) if c is None else ("col", c)
        if y < self._row_y(0):
            r = -1
        else:
            r = int((y - self._row_y(0)) // self.ROW_H)
        if c is None:
            return ("row", r) if r >= 0 else ("corner",)
        return ("cell", r, c)

    def _width_for(self, c):
        return max(self.COL_W, self._f_name.measure(self._headers[c]) + 26)

    def _layout(self):
        self._col_w = [self._width_for(c) for c in range(len(self._headers))]
        self._x = [self.ROWNUM_W]
        for w in self._col_w:
            self._x.append(self._x[-1] + w)
        self._layout_dirty = False

    # ------------------------------------------------------------ model helpers
    def _get(self, r, c):
        return self._headers[c] if r < 0 else self._cells[r][c]

    def _set(self, r, c, val):
        if r < 0:
            self._headers[c] = val
        else:
            self._cells[r][c] = val

    def _ensure_size(self, n_rows, n_cols):
        while len(self._headers) < n_cols:
            self._headers.append("")
            for row in self._cells:
                row.append("")
        while len(self._cells) < n_rows:
            self._cells.append(["" for _ in self._headers])

    def _init_blank(self, n_rows, n_cols):
        self._headers = ["" for _ in range(n_cols)]
        self._cells = [["" for _ in range(n_cols)] for _ in range(n_rows)]
        self._clear_selection()
        self._bad_cells = set()
        self._untitled_cols = set()
        self._last_sig = None
        self._active = None
        self._render_grid()

    @staticmethod
    def _col_letter(i):
        s = ""
        n = i
        while True:
            s = chr(ord("A") + (n % 26)) + s
            n = n // 26 - 1
            if n < 0:
                break
        return s

    # ------------------------------------------------------------ drawing
    def _render_grid(self):
        """Redraw the whole grid (a few ms even for hundreds of cells)."""
        cv = self._canvas
        cv.delete("grid")
        self._layout()
        nr, nc = len(self._cells), len(self._headers)
        self._ids_cell, self._ids_letter, self._ids_row = {}, [], []
        line = self.GRID_LINE
        total_w, total_h = self._x[-1], self._row_y(nr)
        cv.create_rectangle(0, 0, self.ROWNUM_W, self.LETTER_H, fill=self.HDR_BG, outline=line,
                            tags="grid")
        cv.create_rectangle(0, self.LETTER_H, self.ROWNUM_W, self._row_y(0), fill=self.ROW_BG,
                            outline=line, tags="grid")
        cv.create_text(self.ROWNUM_W / 2, (self.LETTER_H + self._row_y(0)) / 2, text="Title",
                       font=self._f_small, fill=self.ROW_FG, tags="grid")
        for c in range(nc):
            x0, x1 = self._x[c], self._x[c + 1]
            rect = cv.create_rectangle(x0, 0, x1, self.LETTER_H, fill=self.HDR_BG, outline=line,
                                       tags="grid")
            txt = cv.create_text((x0 + x1) / 2, self.LETTER_H / 2, text=self._col_letter(c),
                                 font=self._f_small, fill=self.HDR_FG, tags="grid")
            self._ids_letter.append((rect, txt))
            y0, y1 = self.LETTER_H, self._row_y(0)
            rect = cv.create_rectangle(x0, y0, x1, y1, fill=self.NAME_BG, outline=line, tags="grid")
            txt = cv.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=self._headers[c],
                                 font=self._f_name, fill=self.NAME_FG, tags="grid")
            self._ids_cell[(-1, c)] = (rect, txt)
        for r in range(nr):
            y0 = self._row_y(r)
            y1 = y0 + self.ROW_H
            rect = cv.create_rectangle(0, y0, self.ROWNUM_W, y1, fill=self.ROW_BG, outline=line,
                                       tags="grid")
            txt = cv.create_text(self.ROWNUM_W / 2, (y0 + y1) / 2, text=str(r + 1),
                                 font=self._f_small, fill=self.ROW_FG, tags="grid")
            self._ids_row.append((rect, txt))
            bg = self._base_bg(r)
            row = self._cells[r]
            for c in range(nc):
                x0, x1 = self._x[c], self._x[c + 1]
                rect = cv.create_rectangle(x0, y0, x1, y1, fill=bg, outline=line, tags="grid")
                txt = cv.create_text(x1 - 8, (y0 + y1) / 2, text=row[c], anchor="e",
                                     font=self._f_cell, fill=self.CELL_FG, tags="grid")
                self._ids_cell[(r, c)] = (rect, txt)
        # slightly thicker line under the titles sets them apart from the data
        cv.create_line(0, self._row_y(0), total_w, self._row_y(0), fill=line, width=2, tags="grid")
        cv.tag_raise("editor")
        cv.configure(scrollregion=(0, 0, total_w + 1, total_h + 1))
        if self._active is not None:
            r, c = self._active
            if r < nr and c < nc:
                self._place_editor(r, c)
            else:
                self._hide_editor()
        self._apply_selection_styles(update_status=False)
        self._on_canvas_resize()

    def _update_text(self, r, c):
        ids = self._ids_cell.get((r, c))
        if ids:
            self._canvas.itemconfigure(ids[1], text=self._get(r, c))

    def _refresh_all_text(self):
        for (r, c), ids in self._ids_cell.items():
            self._canvas.itemconfigure(ids[1], text=self._get(r, c))
        self._sync_editor()

    # ------------------------------------------------------------ fill the view
    def _on_canvas_resize(self, _e=None):
        try:
            if self._fill_job:
                self.after_cancel(self._fill_job)
            self._fill_job = self.after(80, self._fill_view)
        except tk.TclError:
            self._fill_job = None

    def _fill_view(self):
        """Add empty (untitled) columns / rows until the grid covers the Data area.

        Untitled columns are never used as groups; the grid only grows, so
        nothing you typed is ever removed."""
        self._fill_job = None
        try:
            cw, ch = self._canvas.winfo_width(), self._canvas.winfo_height()
        except tk.TclError:
            return
        if cw < 50 or ch < 50:
            return
        n_cols = len(self._headers) + max(0, -(-(cw - self._x[-1]) // self.COL_W))
        n_rows = len(self._cells) + max(0, -(-(ch - self._row_y(len(self._cells))) // self.ROW_H))
        if n_cols > len(self._headers) or n_rows > len(self._cells):
            self._ensure_size(n_rows, n_cols)
            self._render_grid()

    # ------------------------------------------------------------ editing
    def _place_editor(self, r, c):
        x0, y0, x1, y1 = self._cell_box(r, c)
        cv = self._canvas
        cv.coords(self._editor_win, x0, y0)
        cv.itemconfigure(self._editor_win, width=x1 - x0 + 1, height=y1 - y0 + 1, state="normal")
        hdr = r < 0
        self._editor.configure(justify="center" if hdr else "right",
                               font=self._f_name if hdr else self._f_cell,
                               bg=(self.BAD_BG if (hdr and c in self._untitled_cols) else "#FFFFFF"))

    def _hide_editor(self):
        self._active = None
        try:
            self._canvas.itemconfigure(self._editor_win, state="hidden")
        except tk.TclError:
            pass

    def _sync_editor(self):
        if self._active is None:
            return
        r, c = self._active
        self._edit_guard = True
        try:
            self._edit_var.set(self._get(r, c))
        finally:
            self._edit_guard = False

    def _activate(self, r, c, focus=True):
        nr, nc = len(self._cells), len(self._headers)
        if not (-1 <= r < nr and 0 <= c < nc):
            return "break"
        if self._layout_dirty and [self._width_for(i) for i in range(nc)] != self._col_w:
            self._active = (r, c)
            self._render_grid()      # a title got longer / shorter: re-measure columns
        self._active = (r, c)
        self._sync_editor()
        self._place_editor(r, c)
        if focus:
            self._editor.focus_set()
            self._editor.icursor("end")
            self._editor.selection_clear()
        self._see(r, c)
        return "break"

    def _see(self, r, c):
        cv = self._canvas
        x0, y0, x1, y1 = self._cell_box(r, c)
        sw = max(1, self._x[-1] + 1)
        sh = max(1, self._row_y(len(self._cells)) + 1)
        vx, vy = cv.canvasx(0), cv.canvasy(0)
        vw, vh = cv.winfo_width(), cv.winfo_height()
        if x0 < vx:
            cv.xview_moveto(max(0, x0 - self.ROWNUM_W) / sw)
        elif x1 > vx + vw:
            cv.xview_moveto((x1 - vw + 2) / sw)
        if y0 < vy:
            cv.yview_moveto(max(0, y0 - self._row_y(0)) / sh if r >= 0 else 0)
        elif y1 > vy + vh:
            cv.yview_moveto((y1 - vh + 2) / sh)

    def _step(self, dr, dc, grow=False):
        if self._active is None:
            return "break"
        r, c = self._active[0] + dr, self._active[1] + dc
        if grow and r >= len(self._cells):
            self._ensure_size(r + 1, len(self._headers))
            self._render_grid()
        if grow and c >= len(self._headers):
            self._ensure_size(len(self._cells), c + 1)
            self._render_grid()
        return self._activate(r, c)

    def _maybe_left(self, event):
        if self._editor.index("insert") == 0 and not self._editor.selection_present():
            return self._step(0, -1)

    def _maybe_right(self, event):
        if self._editor.index("insert") == len(self._editor.get()) and not self._editor.selection_present():
            return self._step(0, 1)

    def _on_edit_var(self, *_):
        if self._edit_guard or self._active is None:
            return
        r, c = self._active
        val = self._edit_var.get()
        if val == self._get(r, c):
            return
        self._set(r, c, val)
        self._update_text(r, c)
        if r < 0:
            self._layout_dirty = True
        self._notify_change()

    # ------------------------------------------------------------ mouse
    def _event_xy(self, event):
        return self._canvas.canvasx(event.x), self._canvas.canvasy(event.y)

    def _on_click(self, event):
        hit = self._hit(*self._event_xy(event))
        if not hit:
            return
        kind = hit[0]
        if kind == "corner":
            self._select_all()
        elif kind == "col":
            self._click_col(event, hit[1])
        elif kind == "row":
            self._click_row(event, hit[1])
        else:
            self._click_cell(hit[1], hit[2])
            self._activate(hit[1], hit[2])
        return "break"

    def _on_right_click(self, event):
        hit = self._hit(*self._event_xy(event))
        if not hit:
            return
        if hit[0] == "col" or (hit[0] == "cell" and hit[1] < 0):
            return self._col_menu(event, hit[-1])
        if hit[0] == "row":
            return self._row_menu(event, hit[1])
        if hit[0] == "cell":
            return self._cell_menu(event, hit[1], hit[2])

    def _on_editor_menu(self, event):
        if self._active is None:
            return
        r, c = self._active
        if r < 0:
            return self._col_menu(event, c)
        return self._cell_menu(event, r, c)

    # ------------------------------------------------------------ live updates
    def _set_status(self, text, tone="ok"):
        self._status_var.set(text)
        try:
            self._dot.configure(fg={"ok": self.OK_DOT, "busy": self.BUSY_DOT,
                                    "warn": self.WARN_DOT}.get(tone, self.OK_DOT))
        except tk.TclError:
            pass

    def _notify_change(self, *_):
        """Called on every edit; waits for a short pause in typing, then updates."""
        try:
            if self._live_job:
                self.after_cancel(self._live_job)
            self._set_status("Updating\u2026", "busy")
            self._live_job = self.after(self.LIVE_DELAY_MS, self._live_fire)
        except tk.TclError:
            self._live_job = None

    def _signature(self, dd, df):
        try:
            tail = repr(df.columns.tolist()) + repr(df.values.tolist())
        except Exception:
            tail = ""
        return repr(list(dd.items())) + tail

    def _live_fire(self):
        self._live_job = None
        try:
            dd, df, cats = self.collect()
        except Exception as e:
            self._set_status(f"Can't read the table: {e}", "warn")
            return
        self._refresh_validity()
        n_vals = sum(len(v) for v in dd.values())
        n_groups = sum(1 for v in dd.values() if len(v))
        ignored = len(self._bad_cells)
        extra = (f"  \u00b7  {ignored} cell{'s' if ignored != 1 else ''} ignored (not a number)"
                 if ignored else "")
        if self._untitled_cols:
            letters = ", ".join(self._col_letter(c) for c in sorted(self._untitled_cols))
            extra += f"  \u00b7  give column {letters} a title to use it"
            ignored += 1
        if n_vals == 0:
            msg = "No titled columns with numbers yet \u2014 the plot keeps its last data"
            if self._untitled_cols:
                letters = ", ".join(self._col_letter(c) for c in sorted(self._untitled_cols))
                msg = f"Give column {letters} a title to plot it"
            self._set_status(msg, "warn")
            return
        sig = self._signature(dd, df)
        if sig != self._last_sig:
            self._last_sig = sig
            if self.on_change:
                try:
                    self.on_change(dd, df, cats)
                except Exception as e:
                    traceback.print_exc()
                    self._set_status(f"Plot not updated: {e}", "warn")
                    return
        self._set_status(f"Up to date  \u00b7  {n_groups} groups  \u00b7  {n_vals} values{extra}",
                         "warn" if ignored else "ok")

    def mark_synced(self):
        """Call after data was applied from outside (import) so no redundant redraw runs."""
        try:
            dd, df, _ = self.collect()
            self._last_sig = self._signature(dd, df)
        except Exception:
            self._last_sig = None
        self._refresh_validity()

    def _refresh_validity(self):
        """Tint cells whose text isn't a number, and titles missing over data."""
        bad, untitled = set(), set()
        for c in range(len(self._headers)):
            col = [row[c].strip() for row in self._cells]
            if not any(col):
                continue
            if not self._headers[c].strip():
                untitled.add(c)      # data but no title: not used until it gets one
                continue
            if self._mode != "groups":
                continue
            parsed = [(_sse_to_float(s) is not None) for s in col]
            if not any(parsed):
                continue   # a notes / ID column is skipped as a whole, not an error
            for r, s in enumerate(col):
                if s and not parsed[r]:
                    bad.add((r, c))
        if bad != self._bad_cells or untitled != self._untitled_cols:
            self._bad_cells = bad
            self._untitled_cols = untitled
            self._apply_selection_styles(update_status=False)
            if self._active is not None:
                self._place_editor(*self._active)

    # ------------------------------------------------------------ selection
    def _base_bg(self, r):
        return self.ZEBRA_BG if r % 2 else self.CELL_BG

    def _apply_selection_styles(self, update_status=True):
        cv = self._canvas
        for c, (rect, txt) in enumerate(self._ids_letter):
            on = c in self._sel_cols
            cv.itemconfigure(rect, fill=self.SEL_HDR_BG if on else self.HDR_BG)
            cv.itemconfigure(txt, fill=self.SEL_HDR_FG if on else self.HDR_FG)
        for r, (rect, txt) in enumerate(self._ids_row):
            on = r in self._sel_rows
            cv.itemconfigure(rect, fill=self.SEL_HDR_BG if on else self.ROW_BG)
            cv.itemconfigure(txt, fill=self.SEL_HDR_FG if on else self.ROW_FG)
        for (r, c), (rect, txt) in self._ids_cell.items():
            if r < 0:
                cv.itemconfigure(rect, fill=self.BAD_BG if c in self._untitled_cols else self.NAME_BG)
                continue
            selected = (c in self._sel_cols) or (r in self._sel_rows)
            bad = (r, c) in self._bad_cells
            cv.itemconfigure(rect, fill=(self.SEL_CELL_BG if selected else
                                         self.BAD_BG if bad else self._base_bg(r)))
            cv.itemconfigure(txt, fill=self.BAD_FG if bad else self.CELL_FG)
        n = self._selection_count()
        if n and update_status:
            self._set_status(
                f"Selected: {len(self._sel_cols)} col(s), {len(self._sel_rows)} row(s) \u2014 {n} cell(s)"
            )

    def _selection_count(self):
        nrows, ncols = len(self._cells), len(self._headers)
        if not nrows or not ncols:
            return 0
        return (len(self._sel_cols) * nrows + len(self._sel_rows) * ncols
                - len(self._sel_cols) * len(self._sel_rows))

    def _clear_selection(self):
        self._sel_cols.clear()
        self._sel_rows.clear()
        self._sel_anchor_col = None
        self._sel_anchor_row = None

    def _select_all(self):
        self._sel_cols = set(range(len(self._headers)))
        self._sel_rows = set(range(len(self._cells)))
        self._apply_selection_styles()

    def _click_col(self, event, ci):
        shift = bool(event.state & 0x0001)
        ctrl = bool(event.state & 0x0004) or bool(event.state & 0x8)
        self._sel_rows.clear()
        if shift and self._sel_anchor_col is not None:
            lo, hi = sorted((self._sel_anchor_col, ci))
            self._sel_cols = set(range(lo, hi + 1))
        elif ctrl:
            if ci in self._sel_cols:
                self._sel_cols.discard(ci)
            else:
                self._sel_cols.add(ci)
                self._sel_anchor_col = ci
        else:
            self._sel_cols = {ci}
            self._sel_anchor_col = ci
        self._apply_selection_styles()

    def _click_row(self, event, ri):
        shift = bool(event.state & 0x0001)
        ctrl = bool(event.state & 0x0004) or bool(event.state & 0x8)
        self._sel_cols.clear()
        if shift and self._sel_anchor_row is not None:
            lo, hi = sorted((self._sel_anchor_row, ri))
            self._sel_rows = set(range(lo, hi + 1))
        elif ctrl:
            if ri in self._sel_rows:
                self._sel_rows.discard(ri)
            else:
                self._sel_rows.add(ri)
                self._sel_anchor_row = ri
        else:
            self._sel_rows = {ri}
            self._sel_anchor_row = ri
        self._apply_selection_styles()

    def _click_cell(self, r, c):
        if self._sel_cols or self._sel_rows:
            self._clear_selection()
            self._apply_selection_styles()

    def _on_delete_key(self, event):
        if not (self._sel_cols or self._sel_rows):
            return
        for c in self._sel_cols:
            for r in range(len(self._cells)):
                self._cells[r][c] = ""
        for r in self._sel_rows:
            for c in range(len(self._headers)):
                self._cells[r][c] = ""
        self._refresh_all_text()
        self._notify_change()
        return "break"

    def _on_copy_key(self, event):
        if not (self._sel_cols or self._sel_rows):
            return
        if self._sel_cols and not self._sel_rows:
            cols = sorted(self._sel_cols)
            lines = ["\t".join(self._headers[c] for c in cols)]
            for r in range(len(self._cells)):
                lines.append("\t".join(self._cells[r][c] for c in cols))
        elif self._sel_rows and not self._sel_cols:
            rows = sorted(self._sel_rows)
            lines = ["\t".join(self._cells[r]) for r in rows]
        else:
            rows = sorted(self._sel_rows) if self._sel_rows else list(range(len(self._cells)))
            cols = sorted(self._sel_cols) if self._sel_cols else list(range(len(self._headers)))
            lines = ["\t".join(self._cells[r][c] for c in cols) for r in rows]
        while lines and not lines[-1].strip():
            lines.pop()          # don't copy the empty filler rows
        text = "\n".join(lines)
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
            self._set_status(f"Copied {len(lines)} line(s).")
        except Exception:
            pass
        return "break"

    # --- context menus ---
    def _cell_menu(self, event, r, c):
        # If clicked cell isn't part of current selection, select its column
        if not (c in self._sel_cols or r in self._sel_rows):
            self._sel_rows.clear()
            self._sel_cols = {c}
            self._sel_anchor_col = c
            self._apply_selection_styles()
        m = tk.Menu(self, tearoff=0)
        if self._sel_cols:
            cols_lbl = ", ".join(self._col_letter(x) for x in sorted(self._sel_cols))
            m.add_command(label=f"Insert column left of {self._col_letter(c)}",
                          command=lambda: self.insert_column(c))
            m.add_command(label=f"Insert column right of {self._col_letter(c)}",
                          command=lambda: self.insert_column(c + 1))
            m.add_command(label=f"Delete column(s) {cols_lbl}",
                          command=self.delete_selected_columns)
            m.add_command(label=f"Clear column(s) {cols_lbl}",
                          command=self.clear_selected_columns)
        if self._sel_rows:
            if self._sel_cols:
                m.add_separator()
            rows_lbl = ", ".join(str(x + 1) for x in sorted(self._sel_rows))
            m.add_command(label=f"Insert row above {r+1}",
                          command=lambda: self.insert_row(r))
            m.add_command(label=f"Insert row below {r+1}",
                          command=lambda: self.insert_row(r + 1))
            m.add_command(label=f"Delete row(s) {rows_lbl}",
                          command=self.delete_selected_rows)
        m.add_separator()
        m.add_command(label="Clear selected cells", command=lambda: self._on_delete_key(None))
        m.tk_popup(event.x_root, event.y_root)
        return "break"

    def _col_menu(self, event, ci):
        if ci not in self._sel_cols:
            self._sel_rows.clear()
            self._sel_cols = {ci}
            self._sel_anchor_col = ci
            self._apply_selection_styles()
        sel = sorted(self._sel_cols)
        label = ", ".join(self._col_letter(c) for c in sel)
        m = tk.Menu(self, tearoff=0)
        m.add_command(label=f"Insert column left of {self._col_letter(ci)}",
                      command=lambda: self.insert_column(ci))
        m.add_command(label=f"Insert column right of {self._col_letter(ci)}",
                      command=lambda: self.insert_column(ci + 1))
        m.add_separator()
        m.add_command(label=f"Delete column(s) {label}", command=self.delete_selected_columns)
        m.add_command(label=f"Clear column(s) {label}", command=self.clear_selected_columns)
        m.tk_popup(event.x_root, event.y_root)
        return "break"

    def _row_menu(self, event, ri):
        if ri not in self._sel_rows:
            self._sel_cols.clear()
            self._sel_rows = {ri}
            self._sel_anchor_row = ri
            self._apply_selection_styles()
        sel = sorted(self._sel_rows)
        label = ", ".join(str(r + 1) for r in sel)
        m = tk.Menu(self, tearoff=0)
        m.add_command(label=f"Insert row above {ri+1}", command=lambda: self.insert_row(ri))
        m.add_command(label=f"Insert row below {ri+1}", command=lambda: self.insert_row(ri + 1))
        m.add_separator()
        m.add_command(label=f"Delete row(s) {label}", command=self.delete_selected_rows)
        m.tk_popup(event.x_root, event.y_root)
        return "break"

    # --- actions ---
    def _structure_changed(self):
        self._clear_selection()
        self._render_grid()
        self._sync_editor()
        self._notify_change()

    def add_column(self):
        self.insert_column(self._last_used_col() + 1)

    def _last_used_col(self):
        used = [c for c in range(len(self._headers))
                if self._headers[c].strip() or any(row[c].strip() for row in self._cells)]
        return used[-1] if used else -1

    def insert_column(self, idx):
        idx = max(0, min(idx, len(self._headers)))
        self._headers.insert(idx, "")
        for row in self._cells:
            row.insert(idx, "")
        self._structure_changed()

    def remove_column(self):
        if self._headers:
            self.delete_column(len(self._headers) - 1)

    def delete_column(self, idx):
        if not (0 <= idx < len(self._headers)) or len(self._headers) <= 1:
            return
        self._headers.pop(idx)
        for row in self._cells:
            row.pop(idx)
        self._structure_changed()

    def delete_selected_columns(self):
        if not self._sel_cols:
            self.remove_column()
            return
        for idx in sorted(self._sel_cols, reverse=True):
            if len(self._headers) <= 1:
                break
            self._headers.pop(idx)
            for row in self._cells:
                row.pop(idx)
        self._structure_changed()

    def clear_column(self, idx):
        if 0 <= idx < len(self._headers):
            for row in self._cells:
                row[idx] = ""

    def clear_selected_columns(self):
        for idx in self._sel_cols:
            self.clear_column(idx)
        self._refresh_all_text()
        self._notify_change()

    def add_row(self):
        used = [r for r, row in enumerate(self._cells) if any(v.strip() for v in row)]
        self.insert_row((used[-1] + 1) if used else 0)

    def insert_row(self, idx):
        idx = max(0, min(idx, len(self._cells)))
        self._cells.insert(idx, ["" for _ in self._headers])
        self._structure_changed()

    def remove_row(self):
        if self._cells:
            self.delete_row(len(self._cells) - 1)

    def delete_row(self, idx):
        if not (0 <= idx < len(self._cells)) or len(self._cells) <= 1:
            return
        self._cells.pop(idx)
        self._structure_changed()

    def delete_selected_rows(self):
        if not self._sel_rows:
            self.remove_row()
            return
        for idx in sorted(self._sel_rows, reverse=True):
            if len(self._cells) <= 1:
                break
            self._cells.pop(idx)
        self._structure_changed()

    def clear_all(self):
        if not messagebox.askyesno("Clear", "Clear all cells (keep group names)?", parent=self.winfo_toplevel()):
            return
        for row in self._cells:
            for c in range(len(row)):
                row[c] = ""
        self._refresh_all_text()
        self._notify_change()

    def _on_paste_event(self, event):
        try:
            text = self.clipboard_get()
        except Exception:
            return
        if "\n" not in text.strip("\r\n") and "\t" not in text:
            return               # single value: normal paste into the box
        ar, ac = self._active if self._active is not None else (0, 0)
        rows = [r for r in text.replace("\r", "").split("\n") if r != ""]
        sep = "\t" if any("\t" in r for r in rows) else ("," if any("," in r for r in rows) else None)
        parsed = [r.split(sep) if sep else [r] for r in rows]
        width = max(len(r) for r in parsed)
        self._ensure_size(ar + len(parsed), ac + width)
        for i, row in enumerate(parsed):
            for j, val in enumerate(row):
                self._set(ar + i, ac + j, val.strip())
        self._render_grid()
        self._sync_editor()
        self._notify_change()
        self._set_status(f"Pasted {len(parsed)} \u00d7 {width}", "busy")
        return "break"

    # --- file I/O ---
    def browse_file(self):
        path = filedialog.askopenfilename(
            title="Open spreadsheet",
            filetypes=[("CSV/Excel", "*.csv *.tsv *.xlsx *.xls"), ("All files", "*.*")],
        )
        if not path:
            return
        sheet = None
        try:
            if path.lower().endswith((".xlsx", ".xls")):
                sheet = _pick_excel_sheet_dialog(path)
                if sheet is None:
                    return
                df = pd.read_excel(path, sheet_name=sheet)
            elif path.lower().endswith(".tsv"):
                df = pd.read_csv(path, sep="\t")
            else:
                df = pd.read_csv(path)
        except Exception as e:
            messagebox.showerror("Open", str(e))
            return
        dd = {str(c): [x for x in df[c].tolist() if pd.notna(x)] for c in df.columns}
        self.load_from_dict(dd)
        suffix = f" [{sheet}]" if sheet else ""
        self._status_var.set(f"Loaded {os.path.basename(path)}{suffix} — {len(df)} rows × {len(df.columns)} cols")

    def export_file(self):
        dd, df, _ = self.collect()
        if df.empty:
            messagebox.showinfo("Export", "Grid is empty.")
            return
        wide = pd.DataFrame({k: pd.Series(v) for k, v in dd.items()})
        path = filedialog.asksaveasfilename(defaultextension=".xlsx",
                                            filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")])
        if not path:
            return
        try:
            if path.lower().endswith(".csv"):
                wide.to_csv(path, index=False)
            else:
                wide.to_excel(path, index=False)
        except Exception as e:
            messagebox.showerror("Export", str(e))
            return
        self._status_var.set(f"Saved {os.path.basename(path)}")

    def snapshot(self):
        """Raw grid contents (headers + cell text) so a project can be restored as typed."""
        return (list(self._headers), [list(row) for row in self._cells])

    def restore(self, snap):
        headers, cells = snap
        self._headers = [str(h) for h in headers]
        self._cells = [[str(v) for v in row] for row in cells]
        self._ensure_size(len(self._cells), len(self._headers))   # ragged rows
        for row in self._cells:
            del row[len(self._headers):]
        self._clear_selection()
        self._hide_editor()
        self._render_grid()
        self.mark_synced()

    def load_from_dict(self, dd):
        if not dd:
            self._init_blank(self.DEFAULT_ROWS, self.DEFAULT_COLS)
            return
        names = list(dd.keys())
        max_n = max((len(v) for v in dd.values()), default=0)
        n_rows = max(max_n, self.DEFAULT_ROWS)
        self._headers = [str(n) for n in names]
        self._cells = []
        for r in range(n_rows):
            row = []
            for n in names:
                vals = dd[n]
                row.append("" if r >= len(vals) or vals[r] is None else _sse_fmt(vals[r]))
            self._cells.append(row)
        self._clear_selection()
        self._hide_editor()
        self._last_sig = None
        self._render_grid()

    def collect(self):
        # Only columns with a title are part of the data; untitled columns
        # (including the empty ones that fill the view) are ignored.
        used = [c for c, h in enumerate(self._headers) if h.strip()]
        names = [self._headers[c].strip() for c in used]
        # Preserve the complete table first. If it looks like tidy time-course
        # data, map it as one measurement per row rather than flattening every
        # numeric column into unrelated groups.
        raw_rows = []
        for row in self._cells:
            raw_rows.append({names[i]: (row[c].strip() or None) for i, c in enumerate(used)})
        raw_df = pd.DataFrame(raw_rows, columns=names).dropna(how="all")
        prepared = _prepare_tidy_series_data(raw_df)
        self._mode = "tidy" if prepared is not None else "groups"
        if prepared is not None:
            dd, _series_df, _mapping = prepared
            # Return the original tidy rows so the apply callback can both
            # detect the layout and retain the selected source-column mapping.
            return dd, raw_df, list(dd)
        seen, uniq = {}, []
        for n in names:
            if n in seen:
                seen[n] += 1
                uniq.append(f"{n} ({seen[n]})")
            else:
                seen[n] = 1
                uniq.append(n)
        dd, rows_long = {}, []
        for i, name in enumerate(uniq):
            c = used[i]
            vals = []
            for row in self._cells:
                v = _sse_to_float(row[c])
                if v is not None:
                    vals.append(v)
                    rows_long.append({"group": name, "value": v})
            dd[name] = vals
        df = pd.DataFrame(rows_long, columns=["group", "value"])
        return dd, df, uniq

    def apply(self):
        try:
            dd, df, cats = self.collect()
        except Exception as e:
            messagebox.showerror("Apply", str(e))
            return
        if not any(len(v) > 0 for v in dd.values()):
            messagebox.showwarning("Apply", "No numeric values found.")
            return
        if self.on_apply:
            try:
                self.on_apply(dd, df, cats)
                self._set_status(f"Updated — {len(cats)} groups, "
                                 f"{sum(len(v) for v in dd.values())} values")
            except Exception as e:
                messagebox.showerror("Apply", str(e))


# Backward-compat: keep a Toplevel version in case some other code imports it
class SpreadsheetEditor(tk.Toplevel):
    def __init__(self, master, initial_data=None, on_apply=None,
                 title="Spreadsheet — edit data"):
        super().__init__(master)
        self.title(title)
        self.geometry("980x640")
        frame = SpreadsheetFrame(self, on_apply=lambda dd, df, cats: (
            on_apply(dd, df, cats) if on_apply else None, self.destroy()))
        frame.pack(fill="both", expand=True)
        if initial_data:
            frame.load_from_dict(initial_data)
        try:
            self.transient(master)
        except Exception:
            pass
# =====================================================================
#  End integrated spreadsheet editor
# =====================================================================


def open_config_gui(): 
    import platform 
    root = tk.Tk() 

    # ---- Apply Light Dust Blue theme (NEW) ----
    apply_light_dust_blue_theme(root)

    # Prevent mouse-wheel from silently changing Combobox / Spinbox selections
    # while the user scrolls the surrounding form. This was causing seemingly
    # unrelated fields (e.g. plot type) to change when the user interacted
    # with something else on the page.
    def _swallow_wheel(event):
        return "break"
    for _cls in ("TCombobox", "TSpinbox"):
        root.bind_class(_cls, "<MouseWheel>", _swallow_wheel)
        root.bind_class(_cls, "<Button-4>", _swallow_wheel)
        root.bind_class(_cls, "<Button-5>", _swallow_wheel)
        root.bind_class(_cls, "<Shift-MouseWheel>", _swallow_wheel)

    root.title("Analysis Setup") 
    root.geometry("1600x900") # Larger main window 
    root.resizable(True, True) 

    # =====================================================================
    #  Tabbed panel layout
    #  [top bar: file · Import · Export figure]
    #  [settings tabs + Run | Plot · Data · Results + summary]
    # =====================================================================
    global _RESULTS_PANEL
    apply_pro_inspector_theme(root)
    root.configure(background=C["canvas"])
    root.title("LQuant")
    try:
        _lq_icon = tk.PhotoImage(data=LQUANT_LOGO_64)
        root.iconphoto(True, _lq_icon)
        root._lq_icon = _lq_icon
    except Exception:
        pass
    root.minsize(1100, 680)

    # ---- Top bar --------------------------------------------------------
    topbar = ttk.Frame(root, style="Chrome.TFrame", padding=(14, 9))
    topbar.pack(side="top", fill="x")
    ttk.Frame(root, style="Divider.TFrame", height=1).pack(side="top", fill="x")
    logo_slot = ttk.Frame(topbar, style="Chrome.TFrame")
    logo_slot.pack(side="left")
    file_var = tk.StringVar(value="No file loaded")
    # Loaded files ("projects"): one tab each, click to switch, x to close.
    proj_bar = ttk.Frame(topbar, style="Chrome.TFrame")
    proj_bar.pack(side="left", padx=(4, 0), fill="x", expand=True)
    _proj_empty_lbl = ttk.Label(proj_bar, textvariable=file_var, style="FileName.TLabel")
    _proj_empty_lbl.pack(side="left")
    ttk.Button(topbar, text="Export figure", style="Top.TButton", takefocus=False,
               command=lambda: _export_current_figure()).pack(side="right", padx=(0, 8))
    ttk.Button(topbar, text="Import", style="Top.TButton", takefocus=False,
               command=lambda: import_into_spreadsheet()).pack(side="right", padx=(0, 8))

    # ---- Body: settings panel | workspace --------------------------------
    _paned = ttk.PanedWindow(root, orient="horizontal", style="Dark.TPanedwindow")
    _paned.pack(fill="both", expand=True)

    inspector = TabbedPanel(_paned)
    _dark = DarkScope(root, inspector)
    inspector.scope = _dark
    inspector.add_page("analysis", "Analysis")
    inspector.add_page("plot", "Chart")
    inspector.add_page("sig", "Significance")
    inspector.add_page("groups", "Groups")
    inspector.alias("colors", "groups")
    inspector.show("analysis")

    # Groups tab starts with the plot order list; group colours follow below.
    _gsec = Section(inspector.page("groups"), "Plot order", open_=True)
    _gsec.pack(fill="x")
    groups_body = _gsec.body

    # Footer: Run analysis + auto-update
    ttk.Button(inspector.footer, text="Run analysis", style="RunBig.TButton", takefocus=False,
               command=lambda: _run_holder.get("manual", _run_holder["cb"])()).pack(fill="x")
    auto_update = tk.BooleanVar(value=True)
    _auto_row = ttk.Frame(inspector.footer, style="PanelFoot.TFrame")
    _auto_row.pack(fill="x", pady=(8, 0))
    ttk.Label(_auto_row, text="Live update plot", style="DarkMuted.TLabel").pack(side="left")
    ttk.Checkbutton(_auto_row, variable=auto_update, style="Toggle.TCheckbutton",
                    takefocus=False).pack(side="right")

    # Workspace: Plot / Data / Results on a soft canvas, summary below
    center = ttk.Frame(_paned, style="Canvas.TFrame", padding=(16, 10, 16, 14))
    # Figures inside the current project: Figure 1 | Figure 2 | + ...
    fig_bar = ttk.Frame(center, style="Canvas.TFrame")
    right_nb = ttk.Notebook(center, style="Center.TNotebook")
    plot_tab = ttk.Frame(right_nb, style="Card.TFrame", padding=(8, 8))
    spreadsheet_tab = ttk.Frame(right_nb, style="Card.TFrame", padding=(8, 8))
    results_tab = ttk.Frame(right_nb, style="Card.TFrame", padding=(8, 8))
    right_nb.add(plot_tab, text="Plot")
    right_nb.add(spreadsheet_tab, text="Data")
    right_nb.add(results_tab, text="Results")

    _summary = ttk.Frame(center, style="Card.TFrame", padding=(14, 9))
    _summary.pack(side="bottom", fill="x", pady=(10, 0))
    right_nb.pack(side="top", fill="both", expand=True)
    status_dot = ttk.Label(_summary, text="\u25cf", style="SummaryDot.TLabel")
    status_dot.pack(side="left")
    status_var = tk.StringVar(value="No data loaded  \u00b7  Import a CSV or Excel file to begin")
    ttk.Label(_summary, textvariable=status_var, style="Summary.TLabel").pack(side="left", padx=(8, 0))
    ttk.Label(_summary, text="F5 runs  \u00b7  Ctrl+O adds a file  \u00b7  Ctrl+Tab switches file  \u00b7  Ctrl+T new figure", style="Status.TLabel").pack(side="right")

    _plot_panel = ResultsPanel(plot_tab, show_header=False,
                               welcome="Import data and press Run analysis \u2014 your plot appears here.")
    _plot_panel.pack(fill="both", expand=True)
    _table_panel = ResultsPanel(results_tab, show_header=False,
                                welcome="Statistics output and comparison tables appear here after a run.")
    _table_panel.pack(fill="both", expand=True)
    _RESULTS_PANEL = _ResultsRouter(_plot_panel, _table_panel)
    # Keep pyplot figures off-screen: no pop-up windows that could resize
    # them. plt.show() puts every figure in the Plot tab's page viewer.
    try:
        plt.switch_backend("agg")
    except Exception:
        traceback.print_exc()
    def _plot_activity():
        # Typing in the Data tab redraws the plot quietly in the background;
        # every other redraw brings the Plot tab forward as before.
        try:
            if _live_src["sheet"] and right_nb.select() == str(spreadsheet_tab):
                return
        except NameError:
            pass
        right_nb.select(plot_tab)
    _plot_panel.on_activity = _plot_activity

    _paned.add(inspector, weight=0)
    _paned.add(center, weight=1)
    right_nb.select(spreadsheet_tab)

    def _export_current_figure():
        cur = _plot_panel.nb.select()
        w = root.nametowidget(cur) if cur else None
        fig = getattr(w, "_fig", None)
        if fig is None:
            messagebox.showinfo("Export figure", "Run an analysis first; there is no plot to export yet.")
            return
        _ini = "figure"
        try:
            _pr = projects[_proj_active["i"]]
            _ini = _pr["figures"][_pr["fig_i"]]["name"]
        except Exception:
            pass
        path = filedialog.asksaveasfilename(
            title="Export figure", defaultextension=".png", initialfile=_ini,
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg"), ("TIFF", "*.tif *.tiff")])
        if not path:
            return
        try:
            fig.savefig(path, dpi=300, bbox_inches="tight")
            status_var.set(f"Exported figure to {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Export figure", str(e))

    # Old code still grids a few helpers into `main`; keep it as an unused holder.
    main = ttk.Frame(root)



    # -- Top bar logo: LQuant badge (embedded, no external file needed) --
    def build_toolbar(parent):
        bar = ttk.Frame(parent, style="Chrome.TFrame")
        bar.pack(side="left")
        try:
            logo_img = tk.PhotoImage(data=LQUANT_LOGO_32)
            logo_lbl = ttk.Label(bar, image=logo_img, style="Top.TLabel")
            logo_lbl.image = logo_img
        except Exception:
            logo_lbl = ttk.Label(bar, text="LQ", style="Badge.TLabel")
        logo_lbl.pack(side="left", padx=(0, 9))
        ttk.Label(bar, text="LQuant", style="Brand.TLabel").pack(side="left", padx=(0, 14))
        return bar
    toolbar = build_toolbar(logo_slot)

    # Main layout/content 
    data_dict: Dict[str, List[float]] = {} 
    df_data = pd.DataFrame(columns=["group", "value"]) 
    categories: List[str] = [] 
    def default_ref(cats: List[str]) -> str: 
        return "-dox" if "-dox" in cats else (cats[0] if cats else "") 

    # Vars 
    csv_path = tk.StringVar(value="") 
    analysis = tk.StringVar(value="ANOVA") 
    posthoc = tk.StringVar(value="None") 
    correction= tk.StringVar(value="None") 
    scope = tk.StringVar(value="vs_ref") 
    alpha = tk.StringVar(value="0.05") 
    tick = tk.StringVar(value="auto") 
    ci_level = tk.StringVar(value="0.95") 
    default_ref_var = tk.StringVar(value="") 
    ref_var = tk.StringVar(value="") 
    exclude_var = tk.StringVar(value="") 
    mu_var = tk.StringVar(value="0.0") 
    save_fig = tk.StringVar(value="") 
    export_csv = tk.StringVar(value="") 
    export_xlsx= tk.StringVar(value="") 
    y_label_var = tk.StringVar(value=(load_y_label_history()[0] if load_y_label_history() else "Value")) 
    y_history = load_y_label_history() 
    y_min_var = tk.StringVar(value="") 
    y_max_var = tk.StringVar(value="") 
    current_colors: Dict[str, str] = {} 
    current_series_colors: Dict[str, str] = {}  # per-condition line/area/regression color
    current_hatches: Dict[str, str] = {}        # per-group infill pattern
    current_hatch_colors: Dict[str, str] = {}   # per-group pattern (edge) color
    current_error_colors: Dict[str, str] = {}   # per-group error bar color
    current_point_colors: Dict[str, str] = {}   # per-group point/marker color
    current_outline_colors: Dict[str, str] = {}  # per-group outline color
    selected_groups: Dict[str, tk.BooleanVar] = {} 
    factor_a_var = tk.StringVar(value="") 
    factor_b_var = tk.StringVar(value="") 
    series_factor_var = tk.StringVar(value="") 
    x_col_var = tk.StringVar(value="") 
    x_label_var = tk.StringVar(value="") 
    sig_marker_mode = tk.StringVar(value="asterisks") 
    # NEW: font-size controls
    y_label_fontsize_var = tk.StringVar(value="14")
    y_tick_fontsize_var  = tk.StringVar(value="12")
    y_label_pad_var      = tk.StringVar(value="8")
    x_label_fontsize_var = tk.StringVar(value="14")
    x_tick_fontsize_var  = tk.StringVar(value="12")
    sig_fontsize_var     = tk.StringVar(value="12")
    y_axis_linewidth_var = tk.StringVar(value="1")
    x_axis_linewidth_var = tk.StringVar(value="1")
    adv_show = tk.BooleanVar(value=False) 
    base_gap_factor_var = tk.StringVar(value="0.06") 
    stack_step_factor_var = tk.StringVar(value="0.10") 
    line_height_factor_var= tk.StringVar(value="0.025") 
    collision_k_var = tk.StringVar(value="0.75") 
    top_margin_factor_var = tk.StringVar(value="0.12") 
    show_hists = tk.BooleanVar(value=False) 
    hist_bins = tk.StringVar(value="auto") 
    hist_max = tk.StringVar(value="30") 
    bracket_mode = tk.StringVar(value="Default ref only") 
    bracket_style = tk.StringVar(value="ticks")
    bracket_lw = tk.StringVar(value="1")
    outline_mode = tk.StringVar(value="None")
    outline_color = tk.StringVar(value="#000000")
    outline_width = tk.StringVar(value="1")
    outline_points = tk.BooleanVar(value=True)
    outline_bars = tk.BooleanVar(value=True)
    selected_pairs_var= tk.StringVar(value="") 
    include_nonsig = tk.BooleanVar(value=False) 
    plot_type = tk.StringVar(value="Bar + scatter") 
    interpret_wide_var = tk.BooleanVar(value=False) 
    prev_bracket_mode = {"value": "Default ref only"} 
    display_to_token: Dict[str, str] = {} 
    token_to_display: Dict[str, str] = {} 

    # Capture last results for automation (global option 2) 
    last_results = {"pairwise_results": [], "alpha": 0.05} 
    def _result_hook(res): 
        try: 
            last_results["pairwise_results"] = res.get("pairwise_results", []) or [] 
            last_results["alpha"] = float(res.get("alpha", alpha.get())) 
        except Exception: 
            pass 
    def build_pair_tokens(cats: List[str]) -> List[str]: 
        toks = [] 
        cats_sorted = sorted(cats, key=str) 
        for i in range(len(cats_sorted)): 
            for j in range(i+1, len(cats_sorted)): 
                a, b = cats_sorted[i], cats_sorted[j] 
                toks.append(f"{a}\n{b}") 
        return toks 
    def rebuild_display_maps(cats: List[str]) -> List[str]: 
        display_to_token.clear() 
        token_to_display.clear() 
        tokens = build_pair_tokens(cats) 
        for tok in tokens: 
            a, b = tok.split("\n", 1) 
            disp = f"{a} ↔ {b}" 
            display_to_token[disp] = tok 
            token_to_display[tok] = disp 
        return list(display_to_token.keys()) 

    # Start form rows BELOW the toolbar
    r = 1
    main.grid_columnconfigure(0, weight=1)

    # =========================================================
    # Spreadsheet tab (GraphPad-style): empty placeholder with one
    # Import button until a file is loaded; the editor itself only
    # appears after data exists.
    # =========================================================
    sheet_container = ttk.Frame(spreadsheet_tab)
    sheet_container.pack(fill="both", expand=True)

    placeholder = ttk.Frame(sheet_container, padding=(40, 60))
    placeholder.pack(fill="both", expand=True)
    ttk.Label(placeholder,
              text="No data loaded.",
              font=("TkDefaultFont", 14, "bold")).pack(pady=(0, 6))
    ttk.Label(placeholder,
              text="Import a CSV or Excel file. It is identified and ready to\n"
                   "analyse as soon as it loads; each column becomes one group.",
              justify="center",
              foreground="#566275").pack(pady=(0, 18))

    _import_info = {"kind": "", "mapping": None}
    _sheet_dirty = {"v": False}
    # True while a redraw was started by typing in the Data tab: the plot
    # then updates in the background instead of yanking you to the Plot tab.
    _live_src = {"sheet": False}

    def _apply_from_sheet(dd, df, cats, live=False):
        nonlocal data_dict, df_data, categories
        prev_cats = list(categories)
        prev_cols = list(df_data.columns) if isinstance(df_data, pd.DataFrame) else None
        prev_mapping = _import_info.get("mapping")
        prepared = _prepare_tidy_series_data(df)
        if prepared is not None:
            data_dict, df_data, mapping = prepared
            # A detected time × condition table is ready for the demo-style
            # chart immediately, without making the user guess the mappings.
            # While typing, only re-map when the detected layout changed, so
            # your own plot settings are not reset on every keystroke.
            if not live or mapping != prev_mapping:
                series_factor_var.set(mapping["series_col"])
                x_col_var.set(mapping["x_col"])
                x_label_var.set(mapping["x_label"])
                plot_type.set("Lines (series)")
            _import_info["mapping"] = mapping
            _import_info["kind"] = (f"Detected time course: {mapping.get('x_label') or 'Time'} "
                                    f"\u00d7 {mapping['series_col']}")
        else:
            _import_info["mapping"] = None
            # Columns without any numbers (IDs, notes, empty columns) are not groups.
            _skipped = [k for k, v in dd.items() if not len(v)]
            dd = {k: v for k, v in dd.items() if len(v)}
            if isinstance(df, pd.DataFrame) and "group" in df.columns:
                df = df[df["group"].isin(list(dd))].reset_index(drop=True)
            data_dict, df_data = dd, df
            _import_info["kind"] = "Detected group columns"
            if _skipped:
                _import_info["kind"] += f" (skipped non-numeric: {', '.join(_skipped)})"
        categories = list(data_dict.keys())
        _sheet_dirty["v"] = False
        if not live or not csv_path.get().strip():
            csv_path.set("<from spreadsheet>")
        # Rebuilding the side panel is only needed when the groups themselves
        # changed (renamed / added / removed); plain number edits skip it so
        # your colours, reference group and comparisons stay as they are.
        cols_now = list(df_data.columns) if isinstance(df_data, pd.DataFrame) else None
        if not live or categories != prev_cats or cols_now != prev_cols:
            refresh_groups()
            rebuild_color_rows()

    def _sheet_changed(dd, df, cats):
        """Live update from the Data grid: take the new numbers, redraw the plot."""
        _apply_from_sheet(dd, df, cats, live=True)
        _redraw_after_sheet_edit()

    def _redraw_after_sheet_edit():
        if not auto_update.get():
            return   # "Live update plot" is off: F5 / Run analysis uses the new data
        # Redrawing blocks the window for a moment, so while you are typing in
        # the Data tab it waits for a longer pause; opening the Plot / Results
        # tab redraws straight away if anything is still pending.
        _mark_plot_stale("auto", delay=900)

    # ---- deferred redraws ------------------------------------------------
    _stale = {"v": False, "how": None, "job": None}

    def _on_data_tab():
        try:
            return right_nb.select() == str(spreadsheet_tab)
        except Exception:
            return False

    def _mark_plot_stale(how, delay=900):
        _stale["v"] = True
        if how == "project" or _stale["how"] != "project":
            _stale["how"] = how
        if _stale["job"]:
            root.after_cancel(_stale["job"])
        _stale["job"] = root.after(delay, _flush_stale)

    def _flush_stale(*_a):
        if _stale["job"]:
            try: root.after_cancel(_stale["job"])
            except Exception: pass
            _stale["job"] = None
        if not _stale["v"]:
            return
        if _auto_busy["v"]:
            _stale["job"] = root.after(150, _flush_stale)
            return
        how = _stale["how"]
        _stale["v"], _stale["how"] = False, None
        _live_src["sheet"] = _on_data_tab()
        try:
            if how == "project":
                _proj_run_now()
            else:
                _auto_fire()
        finally:
            _live_src["sheet"] = False

    def _on_center_tab(_e=None):
        if _stale["v"] and not _on_data_tab():
            root.after(15, _flush_stale)    # let the tab paint first, then redraw
    right_nb.bind("<<NotebookTabChanged>>", _on_center_tab, add="+")

    # The real editor is created on first import so it isn't visible empty.
    embedded_sheet = None

    def _ensure_editor():
        nonlocal embedded_sheet
        if embedded_sheet is not None:
            return embedded_sheet
        placeholder.pack_forget()
        embedded_sheet = SpreadsheetFrame(sheet_container, on_apply=_apply_from_sheet,
                                          on_change=_sheet_changed)
        embedded_sheet.pack(fill="both", expand=True)
        return embedded_sheet

    _proj_hooks = {"before_import": lambda: None, "import_failed": lambda: None,
                   "after_import": lambda path, sheet: None}

    def import_into_spreadsheet():
        path = filedialog.askopenfilename(
            title="Import CSV / Excel",
            filetypes=[
                ("CSV or Excel", "*.csv *.tsv *.xlsx *.xls"),
                ("CSV", "*.csv"),
                ("Excel", "*.xlsx *.xls"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext in {".xlsx", ".xls"}:
                sheet = _pick_excel_sheet_dialog(path)
                if sheet is None:
                    return
                df = pd.read_excel(path, sheet_name=sheet)
            elif ext == ".tsv":
                df = pd.read_csv(path, sep="\t")
            else:
                df = pd.read_csv(path)
        except Exception as e:
            print("Import error:\n", traceback.format_exc())
            messagebox.showerror("Import", f"{type(e).__name__}: {e}")
            return
        dd = {str(c): [x for x in df[c].tolist() if pd.notna(x)] for c in df.columns}
        _proj_hooks["before_import"]()
        editor = _ensure_editor()
        editor.load_from_dict(dd)
        # Identify and apply straight away; no extra Apply click needed.
        try:
            g_dd, g_df, g_cats = editor.collect()
        except Exception as e:
            messagebox.showerror("Import", f"Could not read the table: {e}")
            _proj_hooks["import_failed"]()
            return
        if not any(len(v) > 0 for v in g_dd.values()):
            messagebox.showwarning("Import", "No numeric values were found in this file.")
            _proj_hooks["import_failed"]()
            return
        _apply_from_sheet(g_dd, g_df, g_cats)
        csv_path.set(path)
        _proj_hooks["after_import"](path, (sheet if ext in {".xlsx", ".xls"} else None))
        kind = _import_info.get("kind", "")
        n_vals = sum(len(v) for v in data_dict.values())
        editor.mark_synced()
        editor._status_var.set(f"{kind}  \u00b7  {len(categories)} groups  \u00b7  {n_vals} values")
        _sheet_dirty["v"] = False
        right_nb.select(spreadsheet_tab)

    ttk.Label(placeholder, text="Use  Import data\u2026  in the top bar (Ctrl+O).",
              foreground="#566275").pack()

    # Mirror import button in the left form toolbar area so it's reachable
    # without leaving the Setup view.

    # --- end integrated spreadsheet panel -------------------------------

    # =========================================================
    # Form is split into labelled sections so widgets don't collide.
    # Each section owns its own internal 4-column grid.
    # =========================================================

    # Each old section becomes a collapsible section on an inspector page.
    _SECTION_PAGE = {
        "Analysis":             ("analysis", "Test",                 True),
        "References & factors": ("analysis", "References & factors", True),
        "Plot":                 ("plot",     "Chart",                True),
        "Axes":                 ("plot",     "Axes",                 True),
        "Fonts":                ("plot",     "Fonts",                True),
        "Brackets":             ("sig",      "Comparisons",          True),
        "Sig labels":           ("sig",      "Labels",               True),
        "Sig style":            ("sig",      "Bracket style",        True),
    }

    def _section(title):
        page, label, is_open = _SECTION_PAGE.get(title, ("plot", title, True))
        sec = Section(inspector.page(page), label, open_=is_open)
        sec.pack(fill="x")
        f = sec.body
        for c in (1, 3):
            f.grid_columnconfigure(c, weight=1)
        return f

    _run_holder = {"cb": lambda: None}

    # ---- Analysis (statistics only) ------------------------------------
    sec_analysis = _section("Analysis")
    ttk.Label(sec_analysis, text="Primary:").grid(row=0, column=0, sticky="w")
    analysis_cb = ttk.Combobox(
        sec_analysis, textvariable=analysis,
        values=[
            "None",
            "Normality (all)", "ANOVA", "ANOVA (two-way)", "Kruskal",
            "Mann–Whitney (2 groups)", "t_ind_equal", "t_ind_welch",
            "t_paired", "Wilcoxon (paired)", "t_one_sample", "Friedman",
            "Descriptives"
        ],
        width=24, state="readonly"
    )
    analysis_cb.grid(row=0, column=1, sticky="we", padx=(4, 12), pady=2)
    ttk.Label(sec_analysis, text="Post-hoc:").grid(row=0, column=2, sticky="w")
    posthoc_cb = ttk.Combobox(sec_analysis, textvariable=posthoc, values=["None"], width=24, state="readonly")
    posthoc_cb.grid(row=0, column=3, sticky="we", padx=(4, 0), pady=2)

    ttk.Label(sec_analysis, text="Comparison scope:").grid(row=1, column=0, sticky="w")
    scope_cb = ttk.Combobox(sec_analysis, textvariable=scope, values=["vs_ref", "all_pairs"], width=24, state="readonly")
    scope_cb.grid(row=1, column=1, sticky="we", padx=(4, 12), pady=2)
    ttk.Label(sec_analysis, text="Correction:").grid(row=1, column=2, sticky="w")
    ttk.Combobox(sec_analysis, textvariable=correction, values=["None", "bonferroni", "holm", "bh"],
                 width=24, state="readonly").grid(row=1, column=3, sticky="we", padx=(4, 0), pady=2)

    ttk.Label(sec_analysis, text="Alpha:").grid(row=2, column=2, sticky="w")
    ttk.Entry(sec_analysis, textvariable=alpha, width=10).grid(row=2, column=3, sticky="w", padx=(4, 0), pady=2)

    ttk.Label(sec_analysis, text="CI level (0-1):").grid(row=3, column=0, sticky="w")
    ttk.Entry(sec_analysis, textvariable=ci_level, width=10).grid(row=3, column=1, sticky="w", padx=(4, 12), pady=2)
    ttk.Label(sec_analysis, text="One-sample μ:").grid(row=3, column=2, sticky="w")
    ttk.Entry(sec_analysis, textvariable=mu_var, width=10).grid(row=3, column=3, sticky="w", padx=(4, 0), pady=2)

    # ---- Plot (data mapping only) --------------------------------------
    sec_plot = _section("Plot")
    ttk.Label(sec_plot, text="Plot type:").grid(row=0, column=0, sticky="w")
    ttk.Combobox(
        sec_plot, textvariable=plot_type, width=24, state="readonly",
        values=[
            "None",
            "Bar + scatter", "Strip",
            "Mean ± CI", "Line ± CI", "Line (means)",
            "Boxplot", "Violin",
            "Area (quartiles stacked)",
            "Lines (series)", "Areas (series)",
            "Regression (series)",
            "Exponential regression (series)",
            "Regression (global)",
            "Exponential regression (global)",
            "Pie chart"
        ]
    ).grid(row=0, column=1, sticky="we", padx=(4, 12), pady=2)
    ttk.Label(sec_plot, text="Y-axis label:").grid(row=0, column=2, sticky="w")
    y_label_cb = ttk.Combobox(sec_plot, textvariable=y_label_var, values=y_history, width=24)
    y_label_cb.grid(row=0, column=3, sticky="we", padx=(4, 0), pady=2)

    ttk.Label(sec_plot, text="Series factor:").grid(row=1, column=0, sticky="w")
    series_factor_cb = ttk.Combobox(sec_plot, textvariable=series_factor_var, values=[], width=24, state="readonly")
    series_factor_cb.grid(row=1, column=1, sticky="we", padx=(4, 12), pady=2)
    ttk.Label(sec_plot, text="X column (numeric):").grid(row=1, column=2, sticky="w")
    x_col_cb = ttk.Combobox(sec_plot, textvariable=x_col_var, values=[], width=24, state="readonly")
    x_col_cb.grid(row=1, column=3, sticky="we", padx=(4, 0), pady=2)

    ttk.Label(sec_plot, text="X-axis label:").grid(row=2, column=0, sticky="w")
    x_label_entry = ttk.Entry(sec_plot, textvariable=x_label_var, width=24)
    x_label_entry.grid(row=2, column=1, sticky="we", padx=(4, 12), pady=2)

    # ---- Axes (Chart tab) ----------------------------------------------
    sec_axes = _section("Axes")
    ttk.Label(sec_axes, text="Y min:").grid(row=0, column=0, sticky="w")
    ttk.Entry(sec_axes, textvariable=y_min_var, width=10).grid(row=0, column=1, sticky="w", pady=2)
    ttk.Label(sec_axes, text="Y max:").grid(row=1, column=0, sticky="w")
    ttk.Entry(sec_axes, textvariable=y_max_var, width=10).grid(row=1, column=1, sticky="w", pady=2)
    ttk.Label(sec_axes, text="Tick step:").grid(row=2, column=0, sticky="w")
    ttk.Entry(sec_axes, textvariable=tick, width=10).grid(row=2, column=1, sticky="w", pady=2)
    ttk.Label(sec_axes, text="Y axis line (pt):").grid(row=3, column=0, sticky="w")
    ttk.Entry(sec_axes, textvariable=y_axis_linewidth_var, width=10).grid(row=3, column=1, sticky="w", pady=2)
    ttk.Label(sec_axes, text="X axis line (pt):").grid(row=4, column=0, sticky="w")
    ttk.Entry(sec_axes, textvariable=x_axis_linewidth_var, width=10).grid(row=4, column=1, sticky="w", pady=2)
    ttk.Label(sec_axes, text="Leave Y min / max empty for automatic limits.",
              style="DarkMuted.TLabel").grid(row=5, column=0, columnspan=2, sticky="w", pady=(4, 0))

    # ---- Fonts (Chart tab) ---------------------------------------------
    sec_fonts = _section("Fonts")
    ttk.Label(sec_fonts, text="Y label size:").grid(row=0, column=0, sticky="w")
    ttk.Entry(sec_fonts, textvariable=y_label_fontsize_var, width=10).grid(row=0, column=1, sticky="w", pady=2)
    ttk.Label(sec_fonts, text="Y tick size:").grid(row=1, column=0, sticky="w")
    ttk.Entry(sec_fonts, textvariable=y_tick_fontsize_var, width=10).grid(row=1, column=1, sticky="w", pady=2)
    ttk.Label(sec_fonts, text="X label size:").grid(row=2, column=0, sticky="w")
    ttk.Entry(sec_fonts, textvariable=x_label_fontsize_var, width=10).grid(row=2, column=1, sticky="w", pady=2)
    ttk.Label(sec_fonts, text="X tick size:").grid(row=3, column=0, sticky="w")
    ttk.Entry(sec_fonts, textvariable=x_tick_fontsize_var, width=10).grid(row=3, column=1, sticky="w", pady=2)
    ttk.Label(sec_fonts, text="Y label gap:").grid(row=4, column=0, sticky="w")
    ttk.Entry(sec_fonts, textvariable=y_label_pad_var, width=10).grid(row=4, column=1, sticky="w", pady=2)

    # ---- References & factors ------------------------------------------
    sec_refs = _section("References & factors")
    ttk.Label(sec_refs, text="Analysis ref:").grid(row=0, column=2, sticky="w")
    ref_cb = ttk.Combobox(sec_refs, textvariable=ref_var, values=[], width=24, state="readonly")
    ref_cb.grid(row=0, column=3, sticky="we", padx=(4, 0), pady=2)

    ttk.Label(sec_refs, text="Exclude (vs_ref):").grid(row=1, column=0, sticky="w")
    exclude_cb = ttk.Combobox(sec_refs, textvariable=exclude_var, values=[], width=24, state="readonly")
    exclude_cb.grid(row=1, column=1, sticky="we", padx=(4, 12), pady=2)

    ttk.Label(sec_refs, text="Factor A (two-way):").grid(row=2, column=0, sticky="w")
    factor_a_cb = ttk.Combobox(sec_refs, textvariable=factor_a_var, values=[], width=24, state="readonly")
    factor_a_cb.grid(row=2, column=1, sticky="we", padx=(4, 12), pady=2)
    ttk.Label(sec_refs, text="Factor B (two-way):").grid(row=2, column=2, sticky="w")
    factor_b_cb = ttk.Combobox(sec_refs, textvariable=factor_b_var, values=[], width=24, state="readonly")
    factor_b_cb.grid(row=2, column=3, sticky="we", padx=(4, 0), pady=2)

    subj_label = ttk.Label(sec_refs, text="Subject column: ✗ (paired/RM disabled)")
    subj_label.grid(row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))

    # Outline controls live in Groups > Group colors > Outline (one place only).
    _outline_changed = {"cb": lambda: None}

    # ---- Significance tab ----------------------------------------------
    _sig_changed = {"cb": lambda: None}
    sec_brk = _section("Brackets")
    ttk.Label(sec_brk, text="Show bars for:").grid(row=0, column=0, sticky="w")
    bracket_mode_cb = ttk.Combobox(
        sec_brk, textvariable=bracket_mode,
        values=["Default ref only", "All significant", "All (ignore significance)", "Custom"],
        width=24, state="readonly"
    )
    bracket_mode_cb.grid(row=0, column=1, sticky="we", pady=2)
    ttk.Label(sec_brk, text="Reference group:").grid(row=1, column=0, sticky="w")
    default_ref_cb = ttk.Combobox(sec_brk, textvariable=default_ref_var, values=[], width=24, state="readonly")
    default_ref_cb.grid(row=1, column=1, sticky="we", pady=2)

    # Custom: tick exactly the comparisons that should get a bar.
    custom_pairs_frame = ttk.Frame(sec_brk, style="Dark.TFrame")
    custom_pairs_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
    custom_pairs_frame.grid_columnconfigure(0, weight=1)
    _cp_btns = ttk.Frame(custom_pairs_frame, style="Dark.TFrame")
    _cp_btns.grid(row=0, column=0, sticky="w")
    ttk.Label(custom_pairs_frame, text="Tick the comparisons that should get a significance bar:",
              style="DarkMuted.TLabel", wraplength=370, justify="left").grid(row=1, column=0, sticky="w", pady=(6, 4))
    pair_checks_frame = ttk.Frame(custom_pairs_frame, style="Dark.TFrame")
    pair_checks_frame.grid(row=2, column=0, sticky="we")
    include_nonsig_chk = ttk.Checkbutton(custom_pairs_frame, text="Show ticked bars even when not significant",
                                         variable=include_nonsig)
    include_nonsig_chk.grid(row=3, column=0, sticky="w", pady=(8, 0))
    ttk.Label(custom_pairs_frame, text="Off: ticked pairs that are not significant are left out.",
              style="DarkMuted.TLabel").grid(row=4, column=0, sticky="w")
    pair_check_vars: Dict[str, tk.BooleanVar] = {}

    # ---- Labels on the bars --------------------------------------------
    sec_siglbl = _section("Sig labels")
    ttk.Label(sec_siglbl, text="Show as:").grid(row=0, column=0, sticky="w")
    ttk.Combobox(sec_siglbl, textvariable=sig_marker_mode, values=["asterisks", "p-value"],
                 width=24, state="readonly").grid(row=0, column=1, sticky="we", pady=2)
    ttk.Label(sec_siglbl, text="Font size:").grid(row=1, column=0, sticky="w")
    ttk.Entry(sec_siglbl, textvariable=sig_fontsize_var, width=10).grid(row=1, column=1, sticky="w", pady=2)

    # ---- Bracket look --------------------------------------------------
    sec_sigsty = _section("Sig style")
    ttk.Label(sec_sigsty, text="Bracket style:").grid(row=0, column=0, sticky="w")
    bracket_style_cb = ttk.Combobox(
        sec_sigsty, textvariable=bracket_style,
        values=["line", "ticks", "ticks_long"],
        width=12, state="readonly"
    )
    bracket_style_cb.grid(row=0, column=1, sticky="we", pady=2)
    ttk.Label(sec_sigsty, text="Line width (pt):").grid(row=1, column=0, sticky="w")
    ttk.Entry(sec_sigsty, textvariable=bracket_lw, width=10).grid(row=1, column=1, sticky="w", pady=2)

    def _selected_tokens():
        return [s_.strip() for s_ in (selected_pairs_var.get() or "").split(",") if s_.strip()]
    def _sync_pairs_from_checks(*_):
        order = list(pair_check_vars.keys())
        selected_pairs_var.set(",".join(t for t in order if pair_check_vars[t].get()))
    def _set_checks(pred):
        for tok, v in pair_check_vars.items():
            v.set(bool(pred(tok)))
        _sync_pairs_from_checks()
        _sig_changed["cb"]()
    def _vs_ref(tok):
        ref = default_ref_var.get()
        return ref in tok.split("\n", 1)
    for _txt, _pred in (("All", lambda t: True), ("None", lambda t: False), ("vs reference", _vs_ref)):
        ttk.Button(_cp_btns, text=_txt, takefocus=False,
                   command=lambda p_=_pred: _set_checks(p_)).pack(side="left", padx=(0, 6))
    def rebuild_pair_checks(cats: List[str]):
        for w in pair_checks_frame.winfo_children():
            w.destroy()
        pair_check_vars.clear()
        chosen = set(_selected_tokens())
        order = [str(c) for c in cats]
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                a, b = order[i], order[j]
                tok = "\n".join(sorted([a, b], key=str))
                v = tk.BooleanVar(value=tok in chosen)
                pair_check_vars[tok] = v
                ttk.Checkbutton(pair_checks_frame, text=f"{a}  vs  {b}", variable=v,
                                command=_sync_pairs_from_checks).grid(
                    row=len(pair_check_vars) - 1, column=0, sticky="w", pady=1)
        if not pair_check_vars:
            ttk.Label(pair_checks_frame, text="Import data to list the comparisons.",
                      style="DarkMuted.TLabel").grid(row=0, column=0, sticky="w")
        _sync_pairs_from_checks()

    def rebuild_pairs_and_combo(cats: List[str]): 
        rebuild_display_maps(cats) 
        rebuild_pair_checks(cats) 
    def refresh_groups(): 
        nonlocal categories 
        categories = list(data_dict.keys()) 
        def_ref = default_ref(categories) 
        for cbx, var in [(default_ref_cb, default_ref_var), (ref_cb, ref_var), (exclude_cb, exclude_var)]: 
            cbx['values'] = categories + ([ "" ] if cbx is exclude_cb else []) 
        if default_ref_var.get() not in categories: 
            default_ref_var.set(def_ref if def_ref else "") 
        if ref_var.get() not in categories: 
            ref_var.set(default_ref_var.get() if default_ref_var.get() else "") 
        if exclude_var.get() not in categories + [""]: 
            exclude_var.set("") 
        subj_label.configure(text="Subject column: ✓ (paired/RM available)" if "subject" in df_data.columns else "Subject column: ✗ (paired/RM disabled)") 
        factor_candidates = [c for c in df_data.columns if c not in {"value"}] 
        nonnum = [c for c in factor_candidates if not pd.api.types.is_numeric_dtype(df_data[c].dropna().infer_objects())] 
        factor_list = sorted(set([c for c in nonnum if c not in {"group","subject"}] or [c for c in factor_candidates if c not in {"group","subject"}])) 
        factor_a_cb['values'] = factor_list 
        factor_b_cb['values'] = factor_list 
        series_candidates = sorted([c for c in df_data.columns if c not in {"group","value","subject"} and not pd.api.types.is_numeric_dtype(df_data[c].dropna().infer_objects())]) 
        series_factor_cb['values'] = series_candidates 
        if not series_factor_var.get() and series_candidates: 
            series_factor_var.set(series_candidates[0]) 
        numeric_candidates = [c for c in df_data.columns if c not in {"value"} and pd.api.types.is_numeric_dtype(df_data[c].dropna().infer_objects())] 
        x_col_cb['values'] = sorted(numeric_candidates) 
        if not x_col_var.get() and x_col_cb['values']: 
            x_col_var.set("") 
        rebuild_pairs_and_combo(categories) 
        y_label_cb['values'] = load_y_label_history() 
        # Ensure there is a BooleanVar for each category (default True) 
        for g in categories: 
            if g not in selected_groups: 
                selected_groups[g] = tk.BooleanVar(value=True) 
        # Try to refresh ordering list if built 
        try: 
            refresh_order_list() 
        except Exception: 
            pass 
    def update_posthoc_options(*_): 
        a = analysis.get() 
        opts = ["None"] 
        if a == "None": 
            opts = ["None"] 
        elif a == "Normality (all)": 
            opts = ["None"] 
        elif a == "ANOVA": 
            opts = ["None"] 
            if _HAS_TUKEY: opts.append("Tukey HSD") 
            if _HAS_SCPH: opts.append("Games–Howell") 
            opts += ["vs_ref (Welch)","vs_ref (Student)","all_pairs (Welch)","all_pairs (Student)"] 
        elif a == "Kruskal": 
            opts = ["None"] 
            if _HAS_SCPH: opts.append("Dunn's") 
            opts += ["vs_ref (Mann–Whitney)","all_pairs (Mann–Whitney)"] 
        else: 
            opts = ["None"] 
        posthoc_cb['values'] = opts 
        if posthoc.get() not in opts: 
            posthoc.set(opts[0]) 
    try:
        analysis.trace_add("write", update_posthoc_options)
    except Exception:
        analysis.trace("w", update_posthoc_options)
    update_posthoc_options()
    def on_bracket_mode_changed(*_): 
        if bracket_mode.get().startswith("Custom"): 
            if not _selected_tokens(): 
                rebuild_pair_checks(categories) 
                _set_checks(_vs_ref)   # sensible start: everything vs the reference 
            custom_pairs_frame.grid() 
        else: 
            custom_pairs_frame.grid_remove() 
    bracket_mode.trace_add("write", on_bracket_mode_changed) 
    # ---- Group colors (tabbed to save vertical space) ----
    _colors_sec = Section(inspector.page("colors"), "Group colors", open_=True)
    _colors_sec.pack(fill="x")
    colors_frame = _colors_sec.body
    colors_frame.grid_columnconfigure(0, minsize=0)
    colors_frame.grid_columnconfigure(1, weight=0)
    colors_frame.grid_columnconfigure(0, weight=1)

    colors_nb = ttk.Notebook(colors_frame)
    colors_nb.grid(row=0, column=0, sticky="we")

    # One frame per tab. Each frame gets its own rebuild fn.
    tab_fill = ttk.Frame(colors_nb, padding=(6, 6))
    tab_pattern = ttk.Frame(colors_nb, padding=(6, 6))
    tab_error = ttk.Frame(colors_nb, padding=(6, 6))
    tab_points = ttk.Frame(colors_nb, padding=(6, 6))
    tab_series = ttk.Frame(colors_nb, padding=(6, 6))
    tab_outline = ttk.Frame(colors_nb, padding=(6, 6))
    colors_nb.add(tab_fill, text="Fill")
    colors_nb.add(tab_pattern, text="Pattern")
    colors_nb.add(tab_error, text="Error bar")
    colors_nb.add(tab_points, text="Points")
    colors_nb.add(tab_outline, text="Outline")
    colors_nb.add(tab_series, text="Series lines")

    color_buttons: Dict[str, ttk.Button] = {}
    series_color_buttons: Dict[str, ttk.Button] = {}
    error_color_buttons: Dict[str, ttk.Button] = {}
    point_color_buttons: Dict[str, ttk.Button] = {}

    # NEW: hide deselected checkbox (affects plotting only)
    hide_deselected_plot = tk.BooleanVar(value=True)

    # -- Generic color picker helper --
    def _pick_into(store: Dict[str, str], group: str, title: str,
                   buttons: Dict[str, ttk.Button], label_prefix: str = ""):
        cur = store.get(group, "")
        if not (isinstance(cur, str) and cur.startswith("#") and len(cur) in (4, 7)):
            cur = "#777777"
        hex_ = choose_scheme_color(colors_frame, cur, f"{title} for {group}")
        if hex_:
            store[group] = hex_.upper()
            btn = buttons.get(group)
            if btn is not None:
                btn.configure(text=f"{label_prefix}{hex_.upper()}")

    def pick_color_for(group: str):
        _pick_into(current_colors, group, "Choose fill color",
                   color_buttons, label_prefix=f"{group}: ")

    def pick_error_color_for(group: str):
        _pick_into(current_error_colors, group, "Choose error bar color",
                   error_color_buttons, label_prefix=f"{group}: ")

    def pick_point_color_for(group: str):
        _pick_into(current_point_colors, group, "Choose point color",
                   point_color_buttons, label_prefix=f"{group}: ")

    def pick_hatch_color_for(group: str):
        cur = current_hatch_colors.get(group, "") or "#000000"
        hex_ = choose_scheme_color(colors_frame, cur, f"Choose pattern color for {group}")
        if hex_:
            current_hatch_colors[group] = hex_.upper()
            rebuild_color_rows()

    # Patterns offered to the user. Empty = solid (no infill pattern).
    PATTERN_CHOICES = ["(none)", "/", "//", "\\", "\\\\", "x", "xx", ".", "..",
                       "+", "++", "o", "O", "*", "|", "-"]

    def on_hatch_changed(group: str, value: str):
        current_hatches[group] = "" if value == "(none)" else value

    def _clear_children(frame):
        for w in frame.winfo_children():
            w.destroy()

    def _build_simple_color_tab(frame, store: Dict[str, str], buttons: Dict[str, ttk.Button],
                                picker, empty_text="(auto)"):
        """One row per group: [checkbox] [label] [color button]. Single column layout."""
        buttons.clear()
        ttk.Label(frame, text="Group", width=18).grid(row=0, column=1, sticky="w")
        ttk.Label(frame, text="Color").grid(row=0, column=2, sticky="w", padx=(0, 12))
        for i, g in enumerate(categories):
            if g not in selected_groups:
                selected_groups[g] = tk.BooleanVar(value=True)
            row = i + 1
            chk = ttk.Checkbutton(frame, variable=selected_groups[g], text="")
            chk.grid(row=row, column=0, sticky="w", padx=(0, 4), pady=1)
            ttk.Label(frame, text=g, width=18).grid(row=row, column=1,
                                                    sticky="w", padx=(0, 6), pady=1)
            hx = store.get(g, "")
            if not (isinstance(hx, str) and hx.startswith("#") and len(hx) in (4, 7)):
                hx = ""
            btn = ttk.Button(frame, text=f"{g}: {hx or empty_text}",
                             command=lambda gr=g: picker(gr), width=18)
            btn.grid(row=row, column=2, sticky="w", padx=(0, 12), pady=1)
            buttons[g] = btn

    def _build_pattern_tab(frame):
        _clear_children(frame)
        ttk.Label(frame, text="Group", width=18).grid(row=0, column=1, sticky="w")
        ttk.Label(frame, text="Pattern").grid(row=0, column=2, sticky="w", padx=(0, 6))
        ttk.Label(frame, text="Pattern color").grid(row=0, column=3, sticky="w")
        for i, g in enumerate(categories):
            row = i + 1
            if g not in selected_groups:
                selected_groups[g] = tk.BooleanVar(value=True)
            ttk.Checkbutton(frame, variable=selected_groups[g], text="").grid(
                row=row, column=0, sticky="w", padx=(0, 4), pady=1)
            ttk.Label(frame, text=g, width=18).grid(row=row, column=1, sticky="w",
                                                    padx=(0, 6), pady=1)
            cur_h = current_hatches.get(g, "")
            cur_h_label = cur_h if cur_h else "(none)"
            if cur_h_label not in PATTERN_CHOICES:
                cur_h_label = "(none)"
            h_var = tk.StringVar(value=cur_h_label)
            cb = ttk.Combobox(frame, textvariable=h_var, values=PATTERN_CHOICES,
                              state="readonly", width=8)
            cb.grid(row=row, column=2, sticky="w", padx=(0, 6), pady=1)
            cb.bind("<<ComboboxSelected>>",
                    lambda _e, gr=g, var=h_var: on_hatch_changed(gr, var.get()))
            hc = current_hatch_colors.get(g, "")
            ttk.Button(frame, text=(hc or "(auto)"),
                       command=lambda gr=g: pick_hatch_color_for(gr), width=12
                       ).grid(row=row, column=3, sticky="w", padx=(0, 6), pady=1)

    def pick_series_color_for(series: str):
        cur = current_series_colors.get(series, "#777777")
        hex_ = choose_scheme_color(colors_frame, cur, f"Choose line color for {series}")
        if hex_:
            current_series_colors[series] = hex_.upper()
            btn = series_color_buttons.get(series)
            if btn is not None:
                btn.configure(text=hex_.upper())

    def _build_series_color_tab():
        _clear_children(tab_series)
        series_color_buttons.clear()
        ttk.Label(tab_series, text="Condition / series", width=24).grid(row=0, column=0, sticky="w")
        ttk.Label(tab_series, text="Line color").grid(row=0, column=1, sticky="w")
        factor = series_factor_var.get().strip()
        levels = list(map(str, sorted(df_data[factor].dropna().astype(str).unique()))) if factor and factor in df_data.columns else []
        if not levels:
            ttk.Label(tab_series, text="Choose a Series factor in Plot settings to edit series colors.",
                      foreground="#566275").grid(row=1, column=0, columnspan=2, sticky="w", pady=4)
            return
        current_series_colors.update(ensure_colors_for_keys(levels, current_series_colors))
        for i, name in enumerate(levels, start=1):
            ttk.Label(tab_series, text=name, width=24).grid(row=i, column=0, sticky="w", pady=1)
            color = current_series_colors.get(name, "#777777")
            btn = ttk.Button(tab_series, text=color, width=16,
                             command=lambda series=name: pick_series_color_for(series))
            btn.grid(row=i, column=1, sticky="w", pady=1)
            series_color_buttons[name] = btn

    outline_color_buttons: Dict[str, ttk.Button] = {}

    def _build_outline_tab():
        """The only outline control: per-group colour, set-all, width and targets."""
        _clear_children(tab_outline)
        # Same rows as Fill / Error bar / Points: [select] [group] [group: colour]
        _build_simple_color_tab(tab_outline, current_outline_colors, outline_color_buttons,
                                _pick_outline_for, empty_text="(none)")
        r = len(categories) + 1
        allrow = ttk.Frame(tab_outline)
        allrow.grid(row=r, column=1, columnspan=2, sticky="w", pady=(8, 2))
        ttk.Button(allrow, text="Set all\u2026", takefocus=False,
                   command=_pick_outline_all).pack(side="left", padx=(0, 6))
        ttk.Button(allrow, text="Clear all", takefocus=False,
                   command=_clear_outline_all).pack(side="left")
        ttk.Label(tab_outline, text="Width (pt):").grid(row=r + 1, column=1, sticky="w", pady=2)
        ttk.Spinbox(tab_outline, textvariable=outline_width, from_=0.25, to=6, increment=0.25,
                    width=8, command=lambda: _outline_changed["cb"]()).grid(
                        row=r + 1, column=2, sticky="w", pady=2)
        ttk.Label(tab_outline, text="Outline on:").grid(row=r + 2, column=1, sticky="w", pady=2)
        onrow = ttk.Frame(tab_outline)
        onrow.grid(row=r + 2, column=2, sticky="w", pady=2)
        ttk.Checkbutton(onrow, text="Points", variable=outline_points).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(onrow, text="Bars / boxes", variable=outline_bars).pack(side="left")
        ttk.Label(tab_outline, text="No outline is the standard. Give a group a colour to outline it.",
                  style="DarkMuted.TLabel", wraplength=340, justify="left").grid(
                      row=r + 3, column=1, columnspan=2, sticky="w", pady=(6, 0))
        if inspector.scope is not None:
            try: inspector.scope.restyle_tree(tab_outline)
            except Exception: pass

    def _pick_outline_all():
        hex_ = choose_scheme_color(colors_frame, "#000000", "Outline colour for all groups")
        if hex_:
            for g in categories:
                current_outline_colors[g] = hex_.upper()
            _build_outline_tab()
            _outline_changed["cb"]()

    def _clear_outline_all():
        if current_outline_colors:
            current_outline_colors.clear()
            _build_outline_tab()
            _outline_changed["cb"]()

    def _pick_outline_for(group):
        cur = current_outline_colors.get(group) or "#000000"
        hex_ = choose_scheme_color(colors_frame, cur, f"Outline colour for {group}")
        if hex_:
            current_outline_colors[group] = hex_.upper()
            _build_outline_tab()
            _outline_changed["cb"]()

    def _clear_outline_for(group):
        if current_outline_colors.pop(group, None) is not None:
            _build_outline_tab()
            _outline_changed["cb"]()

    def rebuild_color_rows():
        _build_outline_tab()
        _clear_children(tab_fill)
        _clear_children(tab_error)
        _clear_children(tab_points)
        _build_simple_color_tab(tab_fill, current_colors, color_buttons, pick_color_for)
        _build_pattern_tab(tab_pattern)
        _build_simple_color_tab(tab_error, current_error_colors, error_color_buttons,
                                pick_error_color_for)
        _build_simple_color_tab(tab_points, current_point_colors, point_color_buttons,
                                pick_point_color_for)
        _build_series_color_tab()

    toolbar_frame = ttk.Frame(colors_frame)
    toolbar_frame.grid(row=1, column=0, sticky="we", pady=(6, 0))

    def clear_all_colors():
        current_colors.clear()
        current_hatches.clear()
        current_hatch_colors.clear()
        current_error_colors.clear()
        current_point_colors.clear()
        current_outline_colors.clear()
        current_series_colors.clear()
        rebuild_color_rows()

    def set_default_palette():
        # Apply the chosen Prism scheme to fills and series lines;
        # leave patterns/error/point colors as the user set them.
        set_active_scheme(color_scheme_var.get())
        auto = ensure_colors_for_keys(categories, {})
        current_colors.clear()
        current_colors.update(auto)
        current_series_colors.clear()
        rebuild_color_rows()

    color_scheme_var = tk.StringVar(value=ACTIVE_SCHEME["name"])
    scheme_row = ttk.Frame(colors_frame)
    scheme_row.grid(row=2, column=0, sticky="we", pady=(8, 0))
    ttk.Label(scheme_row, text="Color scheme").pack(side="left")
    scheme_cb = ttk.Combobox(scheme_row, textvariable=color_scheme_var,
                             values=list(PRISM_SCHEMES), state="readonly", width=16)
    scheme_cb.pack(side="left", padx=(8, 8))
    scheme_preview = tk.Canvas(scheme_row, height=16, width=120,
                               highlightthickness=0, bg="#FFFFFF")
    scheme_preview.pack(side="left")

    def _draw_scheme_preview():
        scheme_preview.delete("all")
        pal = PRISM_SCHEMES.get(color_scheme_var.get(), [])
        w = 120 / max(1, len(pal))
        for i, hx in enumerate(pal):
            scheme_preview.create_rectangle(i * w, 0, (i + 1) * w, 16,
                                            fill=hx, outline="#D0D0DA")

    def _on_scheme_selected(_e=None):
        _draw_scheme_preview()
        set_default_palette()

    scheme_cb.bind("<<ComboboxSelected>>", _on_scheme_selected)
    _draw_scheme_preview()

    def select_all_groups():
        for g in selected_groups:
            selected_groups[g].set(True)
        rebuild_color_rows()

    def select_only_significant():
        prs = last_results.get("pairwise_results", []) or []
        try:
            a = float(last_results.get("alpha", alpha.get()))
        except Exception:
            a = 0.05
        if not prs:
            messagebox.showinfo("Select only significant",
                                "No pairwise results available from the last run.\nRun an analysis with post-hoc first.")
            return
        def pval_of(r):
            p = r.get("p_adj", r.get("p_raw"))
            try:
                return float(p)
            except Exception:
                return 1.0
        keep = set()
        for r in prs:
            if pval_of(r) <= a:
                if r.get("ref"): keep.add(str(r["ref"]))
                if r.get("group"): keep.add(str(r["group"]))
        if not keep:
            messagebox.showinfo("Select only significant", f"No significant groups found at α={a}.")
            return
        for g in categories:
            if g not in selected_groups:
                selected_groups[g] = tk.BooleanVar(value=True)
            selected_groups[g].set(g in keep)
        rebuild_color_rows()

    ttk.Checkbutton(toolbar_frame, text="Hide deselected groups in plots",
                    variable=hide_deselected_plot).grid(row=0, column=0, sticky="w")
   
    rebuild_color_rows()
    series_factor_cb.bind("<<ComboboxSelected>>", lambda _e: _build_series_color_tab())

    # -- Group ordering (rebuilt) --
    group_order_var = tk.StringVar(value="") 
    order_frame = ttk.Frame(groups_body)
    order_frame.pack(fill="both", expand=True)
    # Listbox with current groups 
    order_list = tk.Listbox(order_frame, height=7, exportselection=False) 
    order_list.grid(row=0, column=0, sticky="nsew") 
    order_frame.grid_columnconfigure(0, weight=1) 
    order_frame.grid_rowconfigure(0, weight=1) 
    # -- Helpers -- 
    def _listbox_items(): 
        return [order_list.get(i) for i in range(order_list.size())] 
    def apply_from_listbox(): 
        """Write the current visible listbox order to CSV field.""" 
        group_order_var.set(",".join(_listbox_items())) 
    def apply_csv_to_listbox(): 
        """Load CSV field into the listbox; append any new categories at the end.""" 
        csv_raw = (group_order_var.get() or "").strip() 
        if not csv_raw: 
            order_list.delete(0, "end") 
            for g in categories: 
                order_list.insert("end", g) 
            return 
        wanted = [g.strip() for g in csv_raw.split(",") if g.strip()] 
        final = [g for g in wanted if g in categories] + [g for g in categories if g not in wanted] 
        order_list.delete(0, "end") 
        for g in final: 
            order_list.insert("end", g) 
    def refresh_order_list(): 
        """Refresh the listbox. If CSV has an order, honor it first.""" 
        if (group_order_var.get() or "").strip(): 
            apply_csv_to_listbox() 
        else: 
            order_list.delete(0, "end") 
            for g in categories: 
                order_list.insert("end", g) 
    def move_selected(delta: int): 
        """Move the selected row up/down by delta (+1 or -1).""" 
        sel = order_list.curselection() 
        if not sel: 
            return 
        i = int(sel[0]) 
        j = i + delta 
        if j < 0 or j >= order_list.size(): 
            return 
        # Swap items i and j 
        a = order_list.get(i) 
        b = order_list.get(j) 
        order_list.delete(j) 
        order_list.insert(j, a) 
        order_list.delete(i) 
        order_list.insert(i, b) 
        order_list.selection_clear(0, "end") 
        order_list.selection_set(j) 
        order_list.activate(j) 
        # Keep CSV in sync with visible list 
        apply_from_listbox() 
    # Buttons column: Up/Down 
    btns_col = ttk.Frame(order_frame) 
    btns_col.grid(row=1, column=0, sticky="we", pady=(8, 0)) 
    ttk.Button(btns_col, text="↑ Up", command=lambda: move_selected(-1)).pack(side="left", fill="x", expand=True, padx=(0, 4)) 
    ttk.Button(btns_col, text="↓ Down", command=lambda: move_selected(+1)).pack(side="left", fill="x", expand=True) 
    # CSV controls 
    csv_col = ttk.Frame(order_frame) 
    csv_col.grid(row=2, column=0, sticky="we", pady=(16, 0)) 
    csv_col.grid_columnconfigure(0, weight=1) 
    ttk.Label(csv_col, text="Group order (CSV)").grid(row=0, column=0, sticky="w") 
    csv_entry = ttk.Entry(csv_col, textvariable=group_order_var, width=20) 
    csv_entry.grid(row=1, column=0, sticky="we", pady=(2, 4)) 
    
    ttk.Button(csv_col, text="Load list", command=apply_csv_to_listbox).grid(row=3, column=0, sticky="we") 
    # Optional helpers: sort by mean (based on data_dict) 
    def sort_by_mean(reverse: bool = False): 
        try: 
            means = [(g, float(np.mean(np.asarray(data_dict.get(g, []), dtype=float)))) for g in categories] 
            means_sorted = sorted(means, key=lambda t: (np.isnan(t[1]), t[1]), reverse=reverse) 
            group_order_var.set(",".join([g for g, _ in means_sorted])) 
            apply_csv_to_listbox() 
        except Exception: 
            messagebox.showwarning("Sort by mean", "Could not compute means for sorting.") 
    ttk.Button(csv_col, text="Sort by mean ↑", command=lambda: sort_by_mean(False)).grid(row=4, column=0, sticky="we", pady=(10, 4)) 
    ttk.Button(csv_col, text="Sort by mean ↓", command=lambda: sort_by_mean(True)).grid(row=5, column=0, sticky="we") 
    # Initial fill 
    refresh_order_list() 

    # -- Run / action buttons row --
    btns = ttk.Frame(main) 
    btns.grid(row=r, column=0, columnspan=4, pady=(6,0), sticky="e") 
    def on_run(): 
        save_y_label_to_history(y_label_var.get()) 
        y_label_cb['values'] = load_y_label_history() 
        # Sync listbox → CSV one more time right before building cfg 
        try: 
            apply_from_listbox() 
        except Exception: 
            pass 
        if not csv_path.get().strip(): 
            messagebox.showerror("Data file required", "Please load a CSV/Excel first."); return 
        if not categories: 
            messagebox.showerror("No data", "No groups were found in the loaded file."); return 
        try: 
            a = float(alpha.get()); assert 0 < a < 1 
        except Exception: 
            messagebox.showerror("Invalid alpha", "Alpha must be 0–1 (e.g., 0.05)"); return 
        tv = tick.get().strip().lower() 
        if tv != "auto": 
            try: float(tv) 
            except Exception: 
                messagebox.showerror("Invalid tick step", "Use 'auto' or a number (e.g., 1000)"); return 
        if analysis.get() == "ANOVA (two-way)": 
            fa, fb = factor_a_var.get().strip(), factor_b_var.get().strip() 
            if not fa or not fb or fa == fb: 
                messagebox.showerror("Two-way ANOVA", "Pick two different factor columns (Factor A and Factor B)."); return 
            if fa not in df_data.columns or fb not in df_data.columns: 
                messagebox.showerror("Two-way ANOVA", "Selected factor columns not found in data."); return 
        if posthoc.get() == "Tukey HSD" and not _HAS_TUKEY: 
            messagebox.showerror("Missing dependency", "Tukey needs 'statsmodels'."); return 
        if posthoc.get() in {"Dunn's","Games–Howell"} and not _HAS_SCPH: 
            messagebox.showerror("Missing dependency", "This post-hoc needs 'scikit-posthocs'."); return 
        if analysis.get() in {"t_paired", "Wilcoxon (paired)", "Friedman"} and "subject" not in df_data.columns: 
            messagebox.showerror("Paired / RM tests", "Data must include 'subject' column."); return 
        if analysis.get() != "None" and ref_var.get() not in categories: 
            messagebox.showerror("Reference", "Analysis ref group not found in data."); return 
        if default_ref_var.get() not in categories: 
            messagebox.showerror("Reference group", "The Significance tab's reference group was not found in the data."); return 
        if exclude_var.get() not in categories + [""]: 
            messagebox.showerror("Exclude", "Exclude must be one of the groups or empty."); return 
        def _is_float(s): 
            try: 
                float(s); return True 
            except: 
                return False 
        for label, var in [ 
            ("Bracket base gap", base_gap_factor_var), 
            ("Stack step", stack_step_factor_var), 
            ("Line height", line_height_factor_var), 
            ("Collision K", collision_k_var), 
            ("Top margin", top_margin_factor_var) 
        ]: 
            if not _is_float(var.get()): 
                messagebox.showerror("Advanced spacing", f"{label} must be numeric."); return 
        if y_min_var.get().strip() != "" and not _is_float(y_min_var.get().strip()): 
            messagebox.showerror("Y-axis", "Y min must be numeric (or leave blank)."); return 
        if y_max_var.get().strip() != "" and not _is_float(y_max_var.get().strip()): 
            messagebox.showerror("Y-axis", "Y max must be numeric (or leave blank)."); return 
        try: 
            hmax = int(float(hist_max.get())) 
            if hmax < 1 or hmax > 30: raise ValueError 
        except Exception: 
            messagebox.showerror("Histograms", "Max histograms must be an integer between 1 and 30."); return 
        # Build selected groups CSV (for plotting hide feature) 
        selected_csv_groups = ",".join([g for g in categories if selected_groups.get(g, tk.BooleanVar(value=True)).get()]) 
        cfg = { 
            "csv": csv_path.get().strip(), 
            "analysis": analysis.get(), 
            "posthoc": posthoc.get(), 
            "correction": correction.get(), 
            "scope": scope.get(), 
            "alpha": alpha.get().strip(), 
            "tick": tick.get().strip(), 
            "default_ref": default_ref_var.get(), 
            "ref": ref_var.get(), 
            "exclude": exclude_var.get().strip(), 
            "mu": mu_var.get().strip(), 
            "y_label": y_label_var.get().strip(), 
            "save_fig": save_fig.get().strip(), 
            "export_csv": export_csv.get().strip(), 
            "export_xlsx": export_xlsx.get().strip(), 
            "base_gap_factor": base_gap_factor_var.get().strip(), 
            "stack_step_factor": stack_step_factor_var.get().strip(), 
            "line_height_factor":line_height_factor_var.get().strip(), 
            "collision_k": collision_k_var.get().strip(), 
            "top_margin_factor": top_margin_factor_var.get().strip(), 
            "show_hists": "True" if show_hists.get() else "False", 
            "hist_bins": hist_bins.get().strip(), 
            "hist_max": hist_max.get().strip(), 
            "bracket_mode": bracket_mode.get().strip(), 
            "bracket_style": bracket_style.get().strip(), 
            "bracket_lw": bracket_lw.get().strip(), 
            "outline_mode": "None",
            "outline_colors_json": json.dumps(dict(current_outline_colors)),
            "outline_color": outline_color.get().strip(),
            "outline_width": outline_width.get().strip(),
            "outline_points": "True" if outline_points.get() else "False",
            "outline_bars": "True" if outline_bars.get() else "False",
            "selected_pairs": selected_pairs_var.get().strip(), 
            "include_nonsig": "True" if include_nonsig.get() else "False", 
            "factor_a": factor_a_var.get().strip(), 
            "factor_b": factor_b_var.get().strip(), 
            "series_factor": series_factor_var.get().strip(), 
            "x_col": x_col_var.get().strip(), 
            "x_label": x_label_var.get().strip(), 
            "color_scheme": color_scheme_var.get(),
            "colors_json": json.dumps(ensure_colors_for_keys(categories, current_colors)),
            "series_colors_json": json.dumps(dict(current_series_colors)),
            "hatches_json": json.dumps(dict(current_hatches)),
            "hatch_colors_json": json.dumps(dict(current_hatch_colors)),
            "error_colors_json": json.dumps(dict(current_error_colors)),
            "point_colors_json": json.dumps(dict(current_point_colors)),
            "plot_type": plot_type.get().strip(), 
            "ci_level": ci_level.get().strip(), 
            "sig_marker_mode": sig_marker_mode.get().strip(), 
            "y_label_fontsize": y_label_fontsize_var.get().strip(), 
            "y_tick_fontsize":  y_tick_fontsize_var.get().strip(), 
            "y_label_pad":      y_label_pad_var.get().strip(), 
            "x_label_fontsize": x_label_fontsize_var.get().strip(), 
            "x_tick_fontsize":  x_tick_fontsize_var.get().strip(), 
            "sig_fontsize":     sig_fontsize_var.get().strip(), 
            "y_axis_linewidth": y_axis_linewidth_var.get().strip(), 
            "x_axis_linewidth": x_axis_linewidth_var.get().strip(), 
            "y_min": y_min_var.get().strip(), 
            "y_max": y_max_var.get().strip(), 
            "group_order": group_order_var.get().strip(), # <— order comes from the mover 
            # NEW 
            "selected_groups": selected_csv_groups, 
            "hide_deselected_plot": "True" if hide_deselected_plot.get() else "False", 
        } 
        execute_analysis(cfg, data_dict, df_data, result_hook=_result_hook) 
    def on_close(): 
        root.destroy() 
    _run_holder["cb"] = on_run

    # =====================================================================
    #  Inspector finishing: one column of fields, context-only rows, status
    # =====================================================================
    for _f in (sec_analysis, sec_plot, sec_refs):
        stack_pairs(_f)
    on_bracket_mode_changed()
    show_when(bracket_mode, lambda m: m in ("Default ref only",) or m.startswith("Custom"),
              sec_brk, "Reference group:")

    # Only show fields that apply to the current choice
    show_when(analysis, lambda a: a in {"ANOVA", "Kruskal"}, sec_analysis, "Post-hoc:")
    show_when(analysis, lambda a: a == "t_one_sample", sec_analysis, "One-sample μ:")
    show_when(analysis, lambda a: a == "ANOVA (two-way)", sec_refs,
              "Factor A (two-way):", "Factor B (two-way):")
    show_when(plot_type, lambda p: "(series)" in p, sec_plot, "Series factor:")
    show_when(plot_type, lambda p: "(series)" in p or "(global)" in p, sec_plot, "X column (numeric):")

    # Top-bar file chip + status bar
    _last_run = {"t": ""}
    def _update_status(*_args, ran=False):
        p = csv_path.get().strip()
        if p.startswith("<"):
            name = "Spreadsheet data"
        else:
            name = os.path.basename(p) if p else ""
        file_var.set(name or "No file loaded")
        if data_dict:
            n_vals = sum(len(v) for v in data_dict.values())
            msg = f"{len(data_dict)} groups  \u00b7  {n_vals} values  \u00b7  {analysis.get()}  \u00b7  \u03b1 = {alpha.get()}"
            if ran:
                import time as _time
                _last_run["t"] = _time.strftime('%H:%M')
            if _last_run.get("summary"):
                msg = (_last_run["summary"] + f"  \u00b7  {len(data_dict)} groups  \u00b7  {n_vals} values"
                       f"  \u00b7  \u03b1 = {alpha.get()}")
            elif _last_run["t"]:
                msg += f"  \u00b7  last run {_last_run['t']}"
            status_var.set(msg)
            status_dot.configure(style="SummaryDotOk.TLabel")
        else:
            status_var.set("No data loaded  \u00b7  Import a CSV or Excel file to begin"
                           if not p else "File loaded  \u00b7  no numeric data found")
            status_dot.configure(style="SummaryDot.TLabel")
    for _v in (csv_path, analysis, alpha):
        _v.trace_add("write", _update_status)
    _update_status()

    def _run_with_status():
        if embedded_sheet is not None and _sheet_dirty["v"]:
            try:
                _dd, _df, _cats = embedded_sheet.collect()
                if any(len(v) > 0 for v in _dd.values()):
                    _apply_from_sheet(_dd, _df, _cats)
            except Exception as e:
                messagebox.showerror("Spreadsheet", str(e)); return
        status_var.set("Running analysis\u2026")
        root.update_idletasks()
        import io as _io, contextlib as _ctx
        _buf = _io.StringIO()
        _RESULTS_PANEL.clear()
        try:
            with _ctx.redirect_stdout(_Tee(sys.__stdout__ if sys.stdout is None else sys.stdout, _buf)):
                on_run()
        finally:
            out = _buf.getvalue().strip()
            if out:
                _table_panel.add_text(out, "Statistics output")
                _table_panel.nb.select(_table_panel.nb.tabs()[0])
            glob = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("Global test")]
            _summ = ""
            if glob:
                import re as _re
                _g = glob[-1][len("Global test"):].strip()
                _m = _re.match(r"\((.*?)\)\s*:\s*(.*)", _g)
                if _m:
                    _parts = [x.strip().replace("=", " = ") for x in _m.group(2).split(",") if x.strip()]
                    _summ = "  \u00b7  ".join([_m.group(1)] + _parts)
                else:
                    _summ = _g
            _last_run["summary"] = _summ
            _update_status(ran=True)
    _run_holder["cb"] = _run_with_status
    root.bind("<F5>", lambda _e: _run_holder.get("manual", _run_holder["cb"])())
    root.bind("<Control-Return>", lambda _e: _run_holder.get("manual", _run_holder["cb"])())
    # Auto-update: re-run shortly after a setting changes (once a first run exists)
    _auto_job = {"id": None}
    _auto_busy = {"v": False}
    def _schedule_auto(*_a, delay=450):
        if _auto_busy["v"] or not auto_update.get() or not data_dict:
            return
        if _auto_job["id"]:
            root.after_cancel(_auto_job["id"])
        _auto_job["id"] = root.after(delay, _auto_fire)
    _outline_changed["cb"] = _schedule_auto
    _sig_changed["cb"] = _schedule_auto
    def _auto_fire():
        _auto_job["id"] = None
        if not (auto_update.get() and data_dict):
            return
        # While typing, a half-finished value (e.g. "1." or an empty box)
        # must not pop up error dialogs: show the message in the status bar.
        _saved = {}
        _note = {"msg": ""}
        def _quiet(title="", message="", *a, **k):
            _note["msg"] = f"Plot not updated \u00b7 {title}: {message}"
            return None
        for _n in ("showerror", "showwarning", "showinfo"):
            _saved[_n] = getattr(messagebox, _n)
            setattr(messagebox, _n, _quiet)
        _auto_busy["v"] = True
        try:
            _run_holder["cb"]()
        except Exception:
            traceback.print_exc()
        finally:
            for _n, _fn in _saved.items():
                setattr(messagebox, _n, _fn)
            if _note["msg"]:
                status_var.set(_note["msg"])
            _live_src["sheet"] = False
            # values the run itself sets must not start another run
            root.after_idle(lambda: _auto_busy.__setitem__("v", False))
            if _auto_job["id"]:
                root.after_cancel(_auto_job["id"]); _auto_job["id"] = None
    # Every setting in the menu redraws the plot: watch all of its variables.
    _NO_LIVE = {"auto_update", "csv_path", "status_var", "file_var", "save_fig", "export_csv",
                "export_xlsx", "interpret_wide_var", "adv_show"}
    for _name, _val in list(locals().items()):
        if _name in _NO_LIVE or _name.startswith("_"):
            continue
        if isinstance(_val, tk.Variable):
            _val.trace_add("write", _schedule_auto)
    _watched_groups = set()
    def _watch_group_vars(*_a):
        for _g, _v in selected_groups.items():
            if _g not in _watched_groups:
                _watched_groups.add(_g)
                _v.trace_add("write", _schedule_auto)
    _watch_group_vars()
    def _manual_run():
        if _auto_job["id"]:
            root.after_cancel(_auto_job["id"]); _auto_job["id"] = None
        _auto_busy["v"] = True
        try:
            _run_with_status()
        finally:
            root.after_idle(lambda: _auto_busy.__setitem__("v", False))
    _run_holder["manual"] = _manual_run
    def _in_panel(w):
        try:
            return str(w).startswith(str(inspector))
        except Exception:
            return False
    _focus_val = {}
    def _on_focus_in(e):
        if _in_panel(e.widget):
            try: _focus_val[str(e.widget)] = e.widget.get()
            except Exception: pass
    def _on_focus_out(e):
        if _in_panel(e.widget):
            try:
                if _focus_val.get(str(e.widget)) != e.widget.get():
                    _schedule_auto()
            except Exception:
                pass
    root.bind_all("<<ComboboxSelected>>", lambda e: _schedule_auto() if _in_panel(e.widget) else None, add="+")
    for _cls in ("TCheckbutton", "TRadiobutton"):
        root.bind_class(_cls, "<ButtonRelease-1>", lambda e: _schedule_auto() if _in_panel(e.widget) else None, add="+")
    def _menu_button(e):
        if not _in_panel(e.widget) or str(e.widget).startswith(str(inspector.footer)):
            return
        _watch_group_vars()
        _schedule_auto()
    for _cls in ("TButton", "Button"):
        root.bind_class(_cls, "<ButtonRelease-1>", _menu_button, add="+")
    for _cls in ("TEntry", "TSpinbox"):
        root.bind_class(_cls, "<FocusIn>", _on_focus_in, add="+")
        root.bind_class(_cls, "<FocusOut>", _on_focus_out, add="+")
        root.bind_class(_cls, "<Return>", lambda e: _schedule_auto() if _in_panel(e.widget) else None, add="+")

    root.bind("<Control-o>", lambda _e: import_into_spreadsheet())
    root.bind("<Command-o>", lambda _e: import_into_spreadsheet())
    # Typing in the grid marks it as edited so Run analysis re-reads it.
    root.bind_all("<KeyRelease>", lambda e: _sheet_dirty.__setitem__("v", True)
                  if embedded_sheet is not None and str(e.widget).startswith(str(embedded_sheet)) else None, add="+")

    # =====================================================================
    #  Projects: several loaded files, each with its own data and settings.
    #  Switching saves the current one (data grid, every menu setting,
    #  colours, order, chosen comparisons) and restores the other.
    # =====================================================================
    _PROJ_SKIP = {"auto_update", "status_var", "file_var", "csv_path"}
    _proj_vars = {n: v for n, v in list(locals().items())
                  if isinstance(v, tk.Variable) and n not in _PROJ_SKIP}
    _proj_dicts = {"current_colors": current_colors, "current_series_colors": current_series_colors,
                   "current_hatches": current_hatches, "current_hatch_colors": current_hatch_colors,
                   "current_error_colors": current_error_colors, "current_point_colors": current_point_colors,
                   "current_outline_colors": current_outline_colors}
    projects: List[dict] = []
    _proj_active = {"i": -1}

    def _proj_snapshot(pr):
        """Store the app's current state into project record pr."""
        nonlocal data_dict, df_data, categories
        if embedded_sheet is not None and _sheet_dirty["v"]:
            try:
                _dd, _df, _cats = embedded_sheet.collect()
                if any(len(v) > 0 for v in _dd.values()):
                    _apply_from_sheet(_dd, _df, _cats)
            except Exception:
                traceback.print_exc()
        _fig_snapshot(_cur_fig(pr))
        pr["data"] = (dict(data_dict), df_data.copy() if isinstance(df_data, pd.DataFrame) else df_data,
                      list(categories))
        pr["sheet"] = embedded_sheet.snapshot() if embedded_sheet is not None else None
        pr["kind"] = _import_info.get("kind", "")

    def _cur_fig(pr):
        """The figure currently shown in project pr (created on first use)."""
        figs = pr.setdefault("figures", [])
        if not figs:
            figs.append({"name": "Figure 1"})
            pr["fig_i"] = 0
        i = pr.get("fig_i", 0)
        if not (0 <= i < len(figs)):
            i = pr["fig_i"] = len(figs) - 1
        return figs[i]

    def _fig_snapshot(fg):
        """Store the menu settings (not the data) into figure record fg."""
        fg["vars"] = {}
        for n, v in _proj_vars.items():
            try: fg["vars"][n] = v.get()
            except Exception: pass
        fg["dicts"] = {n: dict(d) for n, d in _proj_dicts.items()}
        fg["selected"] = {g: bv.get() for g, bv in selected_groups.items()}
        fg["summary"] = _last_run.get("summary", "")

    def _proj_set_vars(pr):
        for n, val in pr.get("vars", {}).items():
            v = _proj_vars.get(n)
            if v is None: continue
            try:
                if v.get() != val: v.set(val)
            except Exception: pass

    def _proj_restore(pr):
        """Load project record pr into the app."""
        nonlocal data_dict, df_data, categories
        fg = _cur_fig(pr)
        for n, d in _proj_dicts.items():
            d.clear(); d.update(fg.get("dicts", {}).get(n, {}))
        _proj_set_vars(fg)
        dd, df, cats = pr["data"]
        data_dict, df_data, categories = dict(dd), df, list(cats)
        refresh_groups()              # resets refs; settings are set again below
        _proj_set_vars(fg)
        for g, val in fg.get("selected", {}).items():
            if g not in selected_groups:
                selected_groups[g] = tk.BooleanVar(value=val)
            else:
                selected_groups[g].set(val)
        try: refresh_order_list()
        except Exception: pass
        rebuild_pair_checks(categories)
        rebuild_color_rows()
        if pr.get("sheet") is not None:
            _ensure_editor().restore(pr["sheet"])
        _sheet_dirty["v"] = False
        _import_info["kind"] = pr.get("kind", "")
        _last_run["summary"] = fg.get("summary", "")
        csv_path.set(pr.get("path", ""))

    def _proj_name(path, sheet):
        base = os.path.basename(path) if path else "Untitled"
        if sheet:
            base = f"{base} \u00b7 {sheet}"
        names = {pr["name"] for pr in projects}
        name, k = base, 2
        while name in names:
            name = f"{base} ({k})"; k += 1
        return name

    def _render_fig_bar():
        for w in fig_bar.winfo_children():
            w.destroy()
        if not (0 <= _proj_active["i"] < len(projects)):
            fig_bar.pack_forget()
            return
        if not fig_bar.winfo_ismapped():
            fig_bar.pack(side="top", fill="x", pady=(0, 6), before=right_nb)
        pr = projects[_proj_active["i"]]
        _cur_fig(pr)
        figs = pr["figures"]
        for i, fg in enumerate(figs):
            on = (i == pr["fig_i"])
            tab = ttk.Frame(fig_bar, style="Canvas.TFrame")
            tab.pack(side="left", padx=(0, 3))
            b = ttk.Button(tab, text=fg["name"], takefocus=False,
                           style="FigTabOn.TButton" if on else "FigTab.TButton",
                           command=lambda j=i: _fig_switch(j))
            b.pack(side="left")
            b.bind("<Double-Button-1>", lambda _e, j=i: _fig_rename(j))
            b.bind("<Button-3>", lambda e, j=i: _fig_menu(e, j))
            b.bind("<Button-2>", lambda e, j=i: _fig_menu(e, j))
            if len(figs) > 1:
                ttk.Button(tab, text="\u00d7", takefocus=False,
                           style="FigCloseOn.TButton" if on else "FigClose.TButton",
                           command=lambda j=i: _fig_close(j)).pack(side="left")
        ttk.Button(fig_bar, text="+  New figure", takefocus=False, style="FigTab.TButton",
                   command=lambda: _fig_new()).pack(side="left", padx=(4, 0))
        ttk.Label(fig_bar, text="Double-click a figure to rename \u00b7 right-click for more",
                  style="Status.TLabel").pack(side="right")

    def _fig_switch(j):
        if not (0 <= _proj_active["i"] < len(projects)):
            return
        pr = projects[_proj_active["i"]]
        if j == pr.get("fig_i", 0) or not (0 <= j < len(pr["figures"])):
            return
        if _auto_job["id"]:
            root.after_cancel(_auto_job["id"]); _auto_job["id"] = None
        _auto_busy["v"] = True
        try:
            _proj_snapshot(pr)            # saves data edits + this figure's settings
            pr["fig_i"] = j
            _proj_restore(pr)
        finally:
            root.after_idle(lambda: _auto_busy.__setitem__("v", False))
        _render_fig_bar()
        root.after_idle(_proj_run_now)

    def _fig_new(src=None):
        """Add a figure; it starts from the current figure's settings."""
        if not (0 <= _proj_active["i"] < len(projects)):
            return "break"
        pr = projects[_proj_active["i"]]
        if _auto_job["id"]:
            root.after_cancel(_auto_job["id"]); _auto_job["id"] = None
        _auto_busy["v"] = True
        try:
            _proj_snapshot(pr)
            base = pr["figures"][pr["fig_i"] if src is None else src]
            names = {f["name"] for f in pr["figures"]}
            k = len(pr["figures"]) + 1
            while f"Figure {k}" in names:
                k += 1
            new = {"name": f"Figure {k}",
                   "vars": dict(base.get("vars", {})),
                   "dicts": {n: dict(d) for n, d in base.get("dicts", {}).items()},
                   "selected": dict(base.get("selected", {})), "summary": ""}
            pr["figures"].append(new)
            pr["fig_i"] = len(pr["figures"]) - 1
            _proj_restore(pr)
        finally:
            root.after_idle(lambda: _auto_busy.__setitem__("v", False))
        _render_fig_bar()
        try: right_nb.select(plot_tab)
        except Exception: pass
        root.after_idle(_proj_run_now)
        return "break"

    def _fig_rename(j):
        if not (0 <= _proj_active["i"] < len(projects)):
            return
        pr = projects[_proj_active["i"]]
        if not (0 <= j < len(pr["figures"])):
            return
        from tkinter import simpledialog
        name = simpledialog.askstring("Rename figure", "Figure name:",
                                      initialvalue=pr["figures"][j]["name"], parent=root)
        if name and name.strip():
            pr["figures"][j]["name"] = name.strip()
            _render_fig_bar()
            if j == pr["fig_i"]:
                try:
                    for t in _plot_panel.nb.tabs():
                        _plot_panel.nb.tab(t, text=name.strip())
                except Exception:
                    pass

    def _fig_close(j):
        if not (0 <= _proj_active["i"] < len(projects)):
            return
        pr = projects[_proj_active["i"]]
        figs = pr["figures"]
        if len(figs) <= 1 or not (0 <= j < len(figs)):
            return
        if not messagebox.askyesno("Delete figure", f"Delete \u201c{figs[j]['name']}\u201d?\n"
                                   "The data stays; only this figure's settings are removed."):
            return
        cur = pr["fig_i"]
        if j != cur:
            figs.pop(j)
            if j < cur:
                pr["fig_i"] = cur - 1
            _render_fig_bar()
            return
        if _auto_job["id"]:
            root.after_cancel(_auto_job["id"]); _auto_job["id"] = None
        _auto_busy["v"] = True
        try:
            _proj_snapshot(pr)           # keep any data edits
            figs.pop(j)
            pr["fig_i"] = min(j, len(figs) - 1)
            _proj_restore(pr)
        finally:
            root.after_idle(lambda: _auto_busy.__setitem__("v", False))
        _render_fig_bar()
        root.after_idle(_proj_run_now)

    def _fig_menu(e, j):
        pr = projects[_proj_active["i"]]
        m = tk.Menu(root, tearoff=0)
        m.add_command(label="Rename\u2026", command=lambda: _fig_rename(j))
        m.add_command(label="Duplicate", command=lambda: _fig_new(src=j))
        if len(pr["figures"]) > 1:
            m.add_separator()
            m.add_command(label="Delete", command=lambda: _fig_close(j))
        try:
            m.tk_popup(e.x_root, e.y_root)
        finally:
            m.grab_release()

    def _cur_fig_name():
        if 0 <= _proj_active["i"] < len(projects):
            return _cur_fig(projects[_proj_active["i"]]).get("name")
        return None
    _plot_panel.fig_title_fn = _cur_fig_name

    def _render_proj_bar():
        _render_fig_bar()
        for w in proj_bar.winfo_children():
            if w is not _proj_empty_lbl:
                w.destroy()
        if not projects:
            _proj_empty_lbl.pack(side="left")
            return
        _proj_empty_lbl.pack_forget()
        for i, pr in enumerate(projects):
            on = (i == _proj_active["i"])
            tab = ttk.Frame(proj_bar, style="Chrome.TFrame")
            tab.pack(side="left", padx=(0, 4))
            ttk.Button(tab, text=pr["name"], takefocus=False,
                       style="ProjTabOn.TButton" if on else "ProjTab.TButton",
                       command=lambda j=i: _proj_switch(j)).pack(side="left")
            ttk.Button(tab, text="\u00d7", takefocus=False,
                       style="ProjCloseOn.TButton" if on else "ProjClose.TButton",
                       command=lambda j=i: _proj_close(j)).pack(side="left")
        ttk.Button(proj_bar, text="+", takefocus=False, style="ProjTab.TButton",
                   command=lambda: import_into_spreadsheet()).pack(side="left", padx=(2, 0))

    def _proj_run_now():
        if not data_dict:
            _RESULTS_PANEL.clear(); _update_status(); return
        _auto_busy["v"] = True
        try:
            _run_with_status()
        except Exception:
            traceback.print_exc()
        finally:
            root.after_idle(lambda: _auto_busy.__setitem__("v", False))

    def _proj_switch(i):
        if i == _proj_active["i"] or not (0 <= i < len(projects)):
            return
        if _auto_job["id"]:
            root.after_cancel(_auto_job["id"]); _auto_job["id"] = None
        _auto_busy["v"] = True
        try:
            if 0 <= _proj_active["i"] < len(projects):
                _proj_snapshot(projects[_proj_active["i"]])
            _proj_active["i"] = i
            _proj_restore(projects[i])
        finally:
            root.after_idle(lambda: _auto_busy.__setitem__("v", False))
        _render_proj_bar()
        if _on_data_tab():
            _mark_plot_stale("project", delay=600)
        else:
            _stale["v"] = False
            root.after_idle(_proj_run_now)

    def _proj_clear_app():
        nonlocal data_dict, df_data, categories
        data_dict = {}
        df_data = pd.DataFrame(columns=["group", "value"])
        categories = []
        _auto_busy["v"] = True
        try:
            refresh_groups()
            rebuild_color_rows()
            if embedded_sheet is not None:
                embedded_sheet.load_from_dict({})
            _last_run["summary"] = ""
            csv_path.set("")
            _RESULTS_PANEL.clear()
        finally:
            root.after_idle(lambda: _auto_busy.__setitem__("v", False))
        _update_status()

    def _proj_close(i):
        if not (0 <= i < len(projects)):
            return
        was_active = (i == _proj_active["i"])
        projects.pop(i)
        if not projects:
            _proj_active["i"] = -1
            _proj_clear_app()
            _render_proj_bar()
            return
        if was_active:
            _proj_active["i"] = -1
            _proj_switch(min(i, len(projects) - 1))
            return
        if i < _proj_active["i"]:
            _proj_active["i"] -= 1
        _render_proj_bar()

    def _before_import():
        if 0 <= _proj_active["i"] < len(projects):
            _auto_busy["v"] = True
            try:
                _proj_snapshot(projects[_proj_active["i"]])
            finally:
                root.after_idle(lambda: _auto_busy.__setitem__("v", False))

    def _import_failed():
        if 0 <= _proj_active["i"] < len(projects):
            _auto_busy["v"] = True
            try:
                _proj_restore(projects[_proj_active["i"]])
            finally:
                root.after_idle(lambda: _auto_busy.__setitem__("v", False))

    def _after_import(path, sheet):
        # A new file starts from the current settings, so similar files look alike.
        pr = {"path": path, "name": _proj_name(path, sheet)}
        projects.append(pr)
        _proj_active["i"] = len(projects) - 1
        _proj_snapshot(pr)
        _render_proj_bar()

    _proj_hooks["before_import"] = _before_import
    _proj_hooks["import_failed"] = _import_failed
    _proj_hooks["after_import"] = _after_import

    def _proj_cycle(step):
        if len(projects) > 1:
            _proj_switch((_proj_active["i"] + step) % len(projects))
        return "break"
    root.bind("<Control-Tab>", lambda _e: _proj_cycle(1))
    root.bind("<Control-Shift-Tab>", lambda _e: _proj_cycle(-1))
    root.bind("<Control-ISO_Left_Tab>", lambda _e: _proj_cycle(-1))
    root.bind("<Control-w>", lambda _e: _proj_close(_proj_active["i"]) if projects else None)
    root.bind("<Control-t>", lambda _e: _fig_new())
    root.bind("<Command-t>", lambda _e: _fig_new())

    def _place_sashes():
        root.update_idletasks()
        w = _paned.winfo_width()
        if w > 900:
            _paned.sashpos(0, 420)
    root.after(60, _place_sashes)

    root.mainloop() 
# Main 
def main(): 
    # Give Windows its own taskbar identity, otherwise the taskbar shows python's icon
    if platform.system() == "Windows":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LQuant.App")
        except Exception:
            pass
    open_config_gui() 
if __name__ == "__main__": 
    main() 
# === Exponential Regression Additions === 
def run_and_plot_exponential_regression(ax, x_vec, y_vec, color="#2F3B52"): 
    x = np.asarray(x_vec, dtype=float) 
    y = np.asarray(y_vec, dtype=float) 
    mask = np.isfinite(x) & np.isfinite(y) & (y > 0) 
    if mask.sum() < 2: 
        ax.text(0.5,0.5,"Not enough positive values",transform=ax.transAxes,ha='center',va='center') 
        return ax 
    logy = np.log(y[mask]) 
    slope, intercept, r, p, stderr = stats.linregress(x[mask], logy) 
    a = np.exp(intercept); b = slope; r2 = r*r 
    xfit = np.linspace(np.nanmin(x[mask]), np.nanmax(x[mask]), 200) 
    yfit = a*np.exp(b*xfit) 
    ax.plot(xfit, yfit, color=color, lw=2, label=f"Exp fit: y={a:.3g}e^({b:.3g}x) R2={r2:.3f}") 
    return ax 
def run_and_plot_exponential_regressions(ax, x_vec, categories, series_means, colors): 
    for series, y in series_means.items(): 
        x = np.asarray(x_vec); y = np.asarray(y) 
        mask = np.isfinite(x) & np.isfinite(y) & (y>0) 
        if mask.sum()<2: continue 
        logy = np.log(y[mask]) 
        slope, intercept, r, p, stderr = stats.linregress(x[mask], logy) 
        a = np.exp(intercept); b = slope; r2 = r*r 
        xfit = np.linspace(np.nanmin(x[mask]), np.nanmax(x[mask]), 200) 
        yfit = a*np.exp(b*xfit) 
        col = colors.get(series,"#2F3B52") 
        ax.plot(xfit, yfit, color=col, lw=2, label=str(series)) 
    return ax

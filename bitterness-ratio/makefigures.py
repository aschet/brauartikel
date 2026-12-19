#!/usr/bin/env python3
# Copyright 2026 Thomas Ascher
# SPDX-License-Identifier: MIT
"""Erzeugt die Abbildungen des Artikels (Vektor-PDF, deutsche Beschriftung)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

import bitterness_ratio as B
from scipy.optimize import brentq

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.6, "pdf.fonttype": 42, "figure.dpi": 150,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})
BLUE, ORANGE, GREEN, VERM, PINK, SKY, YEL, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#7F7F7F")


def comma(ax, digits=None, x=True, y=True):
    def fm(v, _):
        s = f"{v:.{digits}f}" if digits is not None else f"{v:g}"
        return s.replace(".", ",").replace("-", "−")
    if x:
        ax.xaxis.set_major_formatter(FuncFormatter(fm))
    if y:
        ax.yaxis.set_major_formatter(FuncFormatter(fm))


# --- Abbildung 1: Skalen im Vergleich (BU:GU) -------------------------------
P0 = 12.0
k = 4.0                      # Näherung GU ≈ 4·P
XMAX = 1.0                   # offene Klassen enden hier (BE:°P = 4)
fig, ax = plt.subplots(figsize=(6.4, 3.3))
rows = []   # (Beschriftung, [(lo, hi, text, farbe)])
cols = [SKY, GREEN, "#DDDDDD", ORANGE, VERM]
rows.append(("Mosher (1994, S. 35)", [(lo, hi, t or "–", c) for (lo, hi, t), c in
             zip(B.MOSHER, (SKY, GREEN, "#DDDDDD", ORANGE, VERM))]))
rows.append(("Strong (2011)", [(lo, min(hi, XMAX), t, c) for (lo, hi, t), c in
             zip(B.STRONG, (SKY, "#DDDDDD", VERM))]))
rows.append(("Wolf (o. D.)", [(lo / k, min(hi / k, XMAX), t, c) for (lo, hi, t), c in
             zip(B.MMUM, (SKY, GREEN, "#DDDDDD", ORANGE, VERM))]))
# Weiss (2015): nur Zielwerte der Stufen (Faktor mal 2·P), ohne Korrektur; kein Bereich
WEISS = [(x * 2 / k, w, c) for x, w, c in
         zip(B.BRD_FAKTOREN, B.BRD_WORTE, (SKY, GREEN, "#DDDDDD", ORANGE, VERM))]
rows.append(("Weiss (2015)\nbei $\\mathrm{VG}_\\mathrm{s}$ = 85 %", []))
n = len(rows)
for i, (lab, segs) in enumerate(rows):
    y = n - 1 - i
    for lo, hi, t, c in segs:
        ax.add_patch(Rectangle((lo, y - 0.38), hi - lo, 0.76, color=c, lw=0, alpha=0.85))
        if t and hi - lo > 0.06:
            br = {"leicht hopfig": "leicht\nhopfig", "extrem hopfig": "extrem\nhopfig", "extrem malzig": "extrem\nmalzig",
                  "ausgewogen": "ausge-\nwogen", "moderat herb": "moderat\nherb",
                  "sehr mild bis mild": "sehr mild\nbis mild", "mild bis ausgewogen": "mild bis\nausgewogen",
                  "ausgewogen bis herb": "ausgewogen\nbis herb", "herb bis sehr herb": "herb bis\nsehr herb"}
            ax.text((lo + hi) / 2, y, br.get(t, t), ha="center", va="center",
                    fontsize=5.4 if (" bis " in t or hi - lo < 0.12) else 6.2, linespacing=0.95)
for x, wort, c in WEISS:
    ax.plot([x], [0.12], "o", ms=6.5, color=c, mec="black", mew=0.6, zorder=3)
    ax.text(x, -0.2, wort, ha="center", va="center", fontsize=5.8)
ax.set_yticks(range(n))
ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlim(0, XMAX)
ax.set_ylim(-0.6, n - 0.4)
ax.axvline(0.5, color="black", lw=0.9, ls="--")
ax.text(0.505, -0.58, "0,5 BU:GU = 2,0 BE:°P", fontsize=6.5, va="bottom")
ax.grid(axis="y", visible=False)
ax.set_xlabel("BU:GU")
comma(ax, 1, y=False)
top = ax.secondary_xaxis("top", functions=(lambda v: v * k, lambda v: v / k))
top.set_xlabel("BE:°P (GU ≈ 4·P)", fontsize=8)
top.spines["top"].set_visible(True)
comma(top, 1, y=False)
fig.tight_layout()
fig.savefig("fig_baender.pdf")
plt.close(fig)

# --- Abbildung 2: Deutsche Biertypen (BU:GU aus BE und Stammwürze) ----------
fig, ax = plt.subplots(figsize=(6.4, 3.8))
typen = sorted(B.TYPEN, key=lambda t: B.typ_werte(t)["mitte"])
for lo, hi, t in B.MOSHER:
    ax.axvspan(lo, hi, color=GREY, alpha=0.2 if t == "ausgewogen" else 0.07, lw=0)
for i, t in enumerate(typen):
    w = B.typ_werte(t)
    ax.plot([w["lo"], w["hi"]], [i, i], color=BLUE, lw=2.2, alpha=0.45, solid_capstyle="butt")
    ax.plot([w["mitte"]], [i], "o", color=BLUE, ms=5)
ax.set_yticks(range(len(typen)))
ax.set_yticklabels([t[0] for t in typen])
ax.set_xlim(0.2, 1.0)
ax.grid(axis="y", visible=False)
ax.set_xlabel("BU:GU (Punkt: Mitte, Strich: Spanne aus den Grenzwerten)")
comma(ax, 1, y=False)
top = ax.secondary_xaxis("top", functions=(lambda v: v * k, lambda v: v / k))
top.set_xlabel("BE:°P (GU ≈ 4·P)", fontsize=8)
top.spines["top"].set_visible(True)
comma(top, 1, y=False)
fig.tight_layout()
fig.savefig("fig_typen.pdf")
plt.close(fig)

# --- Abbildung 3: Wirkung der Vergärung (RBR und Weiss) -----------------------
fig, ax = plt.subplots(figsize=(6.2, 3.2))
a = np.linspace(0.55, 0.92, 60)
ax.plot(a * 100, 1 + (a - B.RBR_REF), color=BLUE, lw=1.8, label=r"RBR: Faktor $1+(\mathrm{VG}_\mathrm{s}-76{,}55)/100$")
f_b = (1 + (0.85 - B.RBR_REF)) / (1 + (0.85 - a))
ax.plot(a * 100, f_b, color=ORANGE, lw=1.8, ls="--", label="Weiss (2015): Faktor aus $1+(85-\\mathrm{VG}_\\mathrm{s})/100$, auf 76,55 % bezogen")
ax.axhline(1, color=GREY, lw=0.8)
ax.axvline(76.55, color=GREY, lw=0.8, ls=":")
ax.text(76.9, 0.80, "Bezugswert\n76,55 %", fontsize=7.5, color="#444444")
ax.set_xlabel("Scheinbarer Vergärungsgrad [%]")
ax.set_ylabel("Faktor auf BU:GU (bitterer Eindruck)")
ax.set_xlim(55, 92)
comma(ax, 0, y=False)
comma(ax, 2, x=False)
ax.legend(loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig("fig_rbr.pdf")
plt.close(fig)

# --- Abbildung 4: Verschiedene Stile mit den Klassen von Mosher (EBS 2026) -------
# Daten: B.STILE (Kategoriebeschreibungen des European Beer Star 2026)


def plato_einfach(sg):
    """Grad Plato nach 259 − 259/SG wie in Shwayders Tabelle."""
    return 259 - 259 / sg


stile = []
for name, oe, ae, be in B.STILE:
    p_m, ae_m = sum(oe) / 2, sum(ae) / 2
    gu_m = B.gu(p_m)
    adf = (p_m - ae_m) / p_m
    mitte = sum(be) / 2 / gu_m
    stile.append((name, be[0] / gu_m, be[1] / gu_m, mitte, B.rbr(mitte, adf)))
stile.sort(key=lambda t: t[3])
n = len(stile)
fig, ax = plt.subplots(figsize=(6.4, 4.3))
cols = (SKY, GREEN, "#DDDDDD", ORANGE, VERM)
namen = ("extrem\nmalzig", "leicht\nmalzig", "ausge-\nwogen", "leicht\nhopfig", "extrem\nhopfig")
for (lo, hi, _), c, nm in zip(B.MOSHER, cols, namen):
    ax.axvspan(lo, hi, color=c, alpha=0.18, lw=0)
    ax.text((lo + hi) / 2, n - 0.2, nm, ha="center", va="center", fontsize=6.8,
            color="#444444", linespacing=0.9)
for i, (name, lo, hi, mitte, rbr) in enumerate(stile):
    ax.plot([lo, hi], [i, i], color=BLUE, lw=2.2, alpha=0.4, solid_capstyle="butt")
    ax.plot([mitte], [i], "o", color=BLUE, ms=5, label="BU:GU der Mitte" if i == 0 else None)
    ax.plot([rbr], [i], "D", color=ORANGE, ms=4.2, label="RBR der Mitte" if i == 0 else None)
ax.set_yticks(range(n))
ax.set_yticklabels([t[0] for t in stile])
ax.set_xlim(0, 1.1)
ax.set_ylim(-0.6, n + 0.5)
ax.axvline(0.5, color="black", lw=0.9, ls="--")
ax.text(0.505, -0.58, "0,5 BU:GU = 2,0 BE:°P", fontsize=6.5, va="bottom")
ax.grid(axis="y", visible=False)
ax.set_xlabel("BU:GU")
comma(ax, 1, y=False)
top = ax.secondary_xaxis("top", functions=(lambda v: v * k, lambda v: v / k))
top.set_xlabel("BE:°P (GU ≈ 4·P)", fontsize=8)
top.spines["top"].set_visible(True)
comma(top, 1, y=False)
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig("fig_stile.pdf")
plt.close(fig)
print("ok")

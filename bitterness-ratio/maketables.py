#!/usr/bin/env python3
# Copyright 2026 Thomas Ascher
# SPDX-License-Identifier: MIT
"""Erzeugt die Tabellen des Artikels als LaTeX-Dateien."""

import bitterness_ratio as B


def c(v, d=2):
    return f"{v:.{d}f}".replace(".", "{,}").replace("-", "−")


def rng(lo, hi, d=0):
    if abs(lo - hi) < 1e-9:
        return f"${c(lo, d)}$"
    return f"${c(lo, d)}$–${c(hi, d)}$"


# --- Tabelle: Umrechnung °P -> GU ------------------------------------------------
rows = []
for p in (8, 10, 12, 14, 16, 20):
    rows.append(f"{p} & {c(B.sg_from_plato(p), 4)} & {c(B.gu(p), 1)} & {c(B.gu(p) / p, 2)} \\\\")
open("tab_gu.tex", "w").write(
    "\\begin{tabular}{rrrr}\n\\toprule\n"
    "Stammwürze [°P] & Dichte $d_{20/20}$ & GU & GU je °P \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- Tabelle: deutsche Biertypen ------------------------------------------------
rows = []
for t in B.TYPEN:
    name, s1, s2, b1, b2, e1, e2, ref = t
    w = B.typ_werte(t)
    ev = "–" if e1 is None else rng(e1, e2)
    if e1 is None:
        r = "–"
    else:
        r = f"${c(B.rbr(w['mitte'], (e1 + e2) / 200), 2)}$"
    rows.append(f"{name} & {rng(s1, s2, 1)} & {rng(b1, b2)} & {ev} & "
                f"${c(w['mitte'])}$ ({c(w['lo'])}–{c(w['hi'])}) & ${c(w['pmitte'])}$ & {r} \\\\")
open("tab_typen.tex", "w").write(
    "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
    "Biertyp & Stammwürze [°P] & BE & EVG [\\%] & BU:GU & BE:°P & RBR \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- Tabelle: Skalen -------------------------------------------------------------
k = B.gu(12.0) / 12.0
def bg(x):
    return c(x / k)
rows = [
    "Strong (2011) & BU:GU & $\\le 0{,}45$ malzig; $0{,}45$–$0{,}6$ ausgewogen; $\\ge 0{,}6$ bitter & unverändert \\\\",
    "Mosher (1994) & BU:GU & $0{,}28$–$0{,}37$ extrem malzig; –$0{,}44$ leicht malzig; –$0{,}53$ ausgewogen; –$0{,}66$ leicht hopfig; –$0{,}87$ extrem hopfig & unverändert \\\\",
    "\\textcite{MMuM} & BE:°P & $<1$ sehr mild; $1$–$1{,}5$ mild; $1{,}5$–$2{,}5$ ausgewogen; $2{,}5$–$3$ moderat herb; $>3$ sehr herb & "
    f"{bg(1.0)}; {bg(1.5)}; {bg(2.5)}; {bg(3.0)} \\\\",
    "\\textcite{HBForum2015} & BE:°P & Grenzen bei $0{,}5$; $0{,}75$; $1$; $1{,}25$; $1{,}5$ mal $2\\,(1+(85-\\mathrm{VG}_\\mathrm{s})/100)$ & "
    f"{c(0.5 * 2 / k)}; {c(0.75 * 2 / k)}; {c(1.0 * 2 / k)}; {c(1.25 * 2 / k)}; {c(1.5 * 2 / k)}  \\\\",
]
open("tab_skalen.tex", "w").write(
    "\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}p{2.0cm}>{\\raggedright\\arraybackslash}p{1.6cm}X>{\\raggedright\\arraybackslash}p{3.0cm}}\n\\toprule\n"
    "Quelle & Größe & Wertungen & Grenzen als BU:GU bei 12~°P \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabularx}\n")

# --- Tabelle: Rangverschiebung BU:GU -> RBR (Mad Alchemist, BJCP 2008) --------------
rang = [("Saison", 40, 48), ("Kölsch", 47, 50), ("Belgian Tripel", 24, 29),
        ("Eisbock", 16, 10), ("Strong Scotch Ale", 8, 5), ("Scottish Light 60/-", 34, 26),
        ("Sweet Stout", 53, 45), ("Mild", 45, 39), ("Munich Helles", 27, 27),
        ("Northern German Altbier", 57, 57)]
rows = [f"{n} & {a} & {b} & ${'+' if b - a > 0 else ('±' if b == a else '−')}{abs(b - a)}$ \\\\" for n, a, b in rang]
open("tab_rang.tex", "w").write(
    "\\begin{tabular}{lrrr}\n\\toprule\n"
    "Stil (BJCP 2008) & Rang BU:GU & Rang RBR & Änderung \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- Tabelle: Rechenbeispiel RBR ------------------------------------------------
rows = []
for name, adf in (("Bier A", 0.80), ("Bier B", 0.60)):
    bgv = 25 / 50
    rows.append(f"{name} & $1{{,}}050$ & 25 & {c(bgv)} & {int(adf * 100)} & ${c(1 + (adf - B.RBR_REF), 4)}$ & ${c(B.rbr(bgv, adf), 5)}$ \\\\")
open("tab_rbrbsp.tex", "w").write(
    "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
    "& OG & BE & BU:GU & VG$_\\mathrm{s}$ [\\%] & Faktor & RBR \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
# --- Tabelle: dieselbe Hopfung, zwei Formeln, verschiedene Würzestärken --------------
rows = []
for og in (1.040, 1.050, 1.070, 1.090):
    g = B.gu_sg(og)
    ti = B.tinseth_ibu(100.0, og, 60)
    da = B.daniels_ibu(100.0, og, 0.30)
    rows.append(f"${c(og, 3)}$ & {c(g, 0)} & {c(ti, 1)} & {c(ti / g)} & {c(da, 1)} & {c(da / g)} \\\\")
open("tab_modelle.tex", "w").write(
    "\\begin{tabular}{rrrrrr}\n\\toprule\n"
    "OG & GU & BE (Tinseth) & BU:GU & BE (Daniels) & BU:GU \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
# --- Tabelle: Wertungen deutscher Biertypen nach Wolf und Weiss ---------------------
rows = []
for t_ in B.TYPEN:
    name, s1, s2, b1, b2, e1, e2, ref = t_
    w = B.typ_werte(t_)
    vgs = 80.0 if e1 is None else (e1 + e2) / 2
    rows.append(f"{name} & ${c(w['pmitte'])}$ & {B.mmum_wertung(w['pmitte'])} & "
                f"{B.brd_wertung(w['sm'], vgs, w['bm'])} & ${c(vgs, 1) if e1 is not None else '80'}{'' if e1 is not None else '^*'}$ \\\\")
open("tab_wertung.tex", "w").write(
    "\\begin{tabular}{lrllr}\n\\toprule\n"
    "Biertyp & BE:°P & \\textcite{MMuM} & \\textcite{HBForum2015} & VG$_\\mathrm{s}$ [\\%] \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
# --- Tabelle: verschiedene Stile (EBS 2026), BU:GU und BE:°P ------------------------------
def spanne(lo, hi, d=0):
    return f"{c(lo, d)}–{c(hi, d)}"


zeilen = []
for name, oe, ae, be in B.STILE:
    p_m = sum(oe) / 2
    gu_m = B.gu(p_m)
    be_m = sum(be) / 2
    vgs = 100 * (p_m - sum(ae) / 2) / p_m
    zeilen.append((be_m / gu_m, name, oe, be, gu_m, p_m, vgs))
zeilen.sort(key=lambda z: z[0])
rows = []
for bg, name, oe, be, gu_m, p_m, vgs in zeilen:
    rows.append(
        f"{name} & {spanne(*be)} & {c(p_m, 2)} & {c(vgs, 1)} & "
        f"{c(bg, 2)} & {c(B.rbr(bg, vgs / 100), 2)} & "
        f"{c(bg * gu_m / p_m)} \\\\")
open("tab_stile.tex", "w").write(
    "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
    "\\multicolumn{1}{l}{\\textbf{Stil}} & \\multicolumn{1}{r}{\\textbf{Bittere in BE}} &\n"
    "\\multicolumn{1}{r}{\\textbf{Stammwürze in °P}} &\n"
    "\\multicolumn{1}{r}{\\textbf{VG$_\\mathrm{s}$ in \\%}} &\n"
    "\\multicolumn{1}{r}{\\textbf{BU:GU}} &\n"
    "\\multicolumn{1}{r}{\\textbf{RBR}} & \\multicolumn{1}{r}{\\textbf{BE:°P}} \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("ok")

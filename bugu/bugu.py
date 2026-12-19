#!/usr/bin/env python3
# Copyright 2026 Thomas Ascher
# SPDX-License-Identifier: MIT
"""Rechenkern für den Artikel „BU:GU und RBR“: Umrechnung, Skalen, Biertypen."""

LINCOLN_A, LINCOLN_B, LINCOLN_C = 258.6, 258.2, 227.1


def sg_from_plato(p):
    """Relative Dichte d20/20 zum Extraktgehalt p in Masseprozent (Lincoln-Gleichung, Spedding 2016, Gl. 7.7)."""
    return p / (LINCOLN_A - p / LINCOLN_B * LINCOLN_C) + 1.0


def plato_from_sg(sg):
    """Extraktgehalt in Masseprozent aus der relativen Dichte d20/20 (Lincoln-Polynom, Spedding 2016, Gl. 7.8)."""
    return -205.347 * sg**2 + 668.72 * sg - 463.37


def plato_from_sg_asbc(sg):
    """Kontrolle: Regressionsgleichung der ASBC (Wort-3) für die Tafel von Plato."""
    return 135.997 * sg**3 - 630.272 * sg**2 + 1111.14 * sg - 616.868


def gu(p):
    """Gravity Units (GU) zum Extraktgehalt p: (d20/20 − 1)·1000."""
    return (sg_from_plato(p) - 1.0) * 1000.0


def gu_sg(sg):
    return (sg - 1.0) * 1000.0


def bugu(ibu, p):
    """BU:GU aus IBU und Stammwürze in °P."""
    return ibu / gu(p)


def ibu_per_p(ibu, p):
    return ibu / p


RBR_REF = 0.7655  # mittlerer scheinbarer Vergärungsgrad der Stile, BJCP 2008 (Shwayder)


def rbr(bg, adf):
    """Relative Bitterness Ratio: BU:GU·(1 + (ADF − 76,55)/100) mit ADF in Prozent; hier ADF als Bruch."""
    return bg * (1.0 + (adf - RBR_REF))


def brd_basis(p, vgs):
    """BRD: IBU-Wert der Mitte der Skala, base = P·2·(1 + (85 − VGs)/100), VGs in %."""
    return p * 2.0 * (1.0 + (85.0 - vgs) / 100.0)


def tinseth_ibu(alpha_mg_l, og, minutes):
    """IBU nach Tinseth (1997): Dichtefaktor 1,65·0,000125^(OG−1), Zeitfaktor (1−e^(−0,04 t))/4,15."""
    import math
    return alpha_mg_l * 1.65 * 0.000125 ** (og - 1.0) * (1 - math.exp(-0.04 * minutes)) / 4.15


def daniels_ibu(alpha_mg_l, og, u):
    """IBU nach Daniels (1996), Gl. IBU #2 in der Form mg/L·U/C mit C = 1 + (OG−1,050)/0,2 für OG > 1,050."""
    c = 1.0 + max(0.0, og - 1.050) / 0.2
    return alpha_mg_l * u / c


# Skalen -------------------------------------------------------------------
# MMuM (IBU/°P): Grenzen der Wertungen
MMUM = [(0.0, 1.0, "sehr mild"), (1.0, 1.5, "mild"), (1.5, 2.5, "ausgewogen"),
        (2.5, 3.0, "moderat herb"), (3.0, 9.9, "sehr herb")]
# BRD: Grenzen als Vielfache von base (Wertungen laufen paarweise ineinander)
BRD_FAKTOREN = (0.5, 0.75, 1.0, 1.25, 1.5)
BRD_WORTE = ("sehr mild", "mild", "ausgewogen", "herb", "sehr herb")
# Mosher 1994, S. 35 (BU:GU); dieselben Grenzen in Mosher 2015, S. 261
MOSHER = [(0.28, 0.37, "extrem malzig"), (0.37, 0.44, "leicht\nmalzig"),
          (0.44, 0.53, "ausgewogen"), (0.53, 0.66, "leicht hopfig"), (0.66, 0.87, "extrem hopfig")]
# Strong 2011, S. 164
STRONG = [(0.0, 0.45, "malzig"), (0.45, 0.6, "ausgewogen"), (0.6, 1.2, "bitter")]

def mmum_wertung(ibu_je_p):
    for lo, hi, t in MMUM:
        if ibu_je_p < hi:
            return t
    return MMUM[-1][2]


def brd_wertung(p, vgs, ibu):
    """Wertung des Brew Recipe Developer (Schwellen als Vielfache von base, Übergangsstufen)."""
    base = brd_basis(p, vgs)
    l = [f * base for f in BRD_FAKTOREN]
    w = BRD_WORTE
    if ibu <= l[0]:
        return w[0]
    if ibu <= l[1]:
        return f"{w[0]} – {w[1]}"
    if ibu <= l[2]:
        return f"{w[1]} – {w[2]}"
    if ibu <= l[3]:
        return f"{w[2]} – {w[3]}"
    if ibu <= l[4]:
        return f"{w[3]} – {w[4]}"
    return w[4]


# Deutsche Biertypen nach Narziß et al. (2017), Abschn. 7.10 und 8.4:
# (Name, SW_lo, SW_hi, BE_lo, BE_hi, EVG_lo, EVG_hi, Fundstelle)
TYPEN = [
    ("Helles Lagerbier", 11.5, 11.5, 14, 22, 82, 87, "7.10.1"),
    ("Helles Export (sehr hell)", 12.5, 12.9, 18, 28, 80, 83, "7.10.2"),
    ("Pilsener (Südbayern)", 11.5, 12.3, 30, 35, 80, 85, "7.10.3"),
    ("Märzenbier", 13.3, 13.3, 20, 26, None, None, "7.10.5"),
    ("Heller Bock", 16.5, 17.0, 28, 35, 80, 83, "7.10.4"),
    ("Dunkles (bayerisch)", 12.2, 12.8, 18, 25, 75, 78, "7.10.6"),
    ("Dunkler Bock", 16.0, 17.0, 22, 30, None, None, "7.10.6"),
    ("Rauchbier", 12.5, 13.5, 20, 24, 72, 80, "7.10.8"),
    ("Kölsch", 11.2, 11.8, 16, 34, 79, 85, "8.4.2"),
    ("Altbier", 11.2, 12.0, 28, 40, 71, 85, "8.4.1"),
    ("Weizenbier (hell)", 11.0, 12.0, 12, 18, 78, 85, "8.4.3"),
]


def typ_werte(t):
    """BU:GU und IBU/°P der Mitte und der Grenzen eines Biertyps."""
    _, s1, s2, b1, b2, *_ = t
    sm, bm = (s1 + s2) / 2, (b1 + b2) / 2
    return dict(mitte=bm / gu(sm), lo=b1 / gu(s2), hi=b2 / gu(s1),
                pmitte=bm / sm, plo=b1 / s2, phi=b2 / s1, sm=sm, bm=bm)


# Kategoriebeschreibungen des European Beer Star (EBS) 2026 (github.com/aschet/beer-style-ranges, ebs/2026.csv):
# (Name, Stammwürze in °P, scheinbarer Extrakt in GG-%, Bittereinheiten). Je zwei Stile pro Klasse nach Mosher (1994,
# BU:GU der Mittelwerte).
STILE = [
    ("Hefeweizen hell", (11.0, 14.0), (2.0, 4.0), (10, 20)),
    ("Baltic Porter", (18.0, 22.0), (4.0, 6.0), (20, 40)),
    ("Helles", (11.0, 11.9), (2.0, 3.0), (15, 25)),
    ("Tripel", (16.0, 22.0), (2.5, 4.0), (20, 40)),
    ("Export", (12.0, 14.0), (2.3, 3.5), (18, 30)),
    ("Dubbel", (13.0, 18.0), (2.5, 4.0), (20, 40)),
    ("Schwarzbier", (11.0, 13.0), (2.0, 4.0), (22, 32)),
    ("Pale Ale", (11.0, 14.0), (2.0, 4.0), (20, 40)),
    ("Ležák", (11.0, 12.9), (2.5, 4.5), (20, 45)),
    ("Pilsner", (11.0, 12.9), (1.5, 3.0), (25, 50)),
]


if __name__ == "__main__":
    for p in (8, 10, 12, 14, 16, 20):
        print(p, round(gu(p), 1), round(gu(p) / p, 3))
    for t in TYPEN:
        w = typ_werte(t)
        print(f"{t[0]:28s} {w['mitte']:.2f} ({w['lo']:.2f}–{w['hi']:.2f})  IBU/P {w['pmitte']:.2f}")

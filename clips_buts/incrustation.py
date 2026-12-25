"""Le score affiché par la télé : le trouver, puis le recoller en haut de la vidéo verticale.

Dans la vidéo exemple, le cadre vertical coupait le score (« 3 RMA »). Le score est la partie
du haut de l'image qui ne bouge pas d'un plan à l'autre et qui a des contours nets (du texte).
"""

from dataclasses import dataclass

import cv2
import numpy as np

BANDE_HAUT = 0.25       # on cherche le score dans le quart du haut
PROCHE = 15.0           # un pixel est « comme d'habitude » s'il est à moins de ça (sur 255) de sa médiane...
PRESENT = 0.5           # ...sur au moins cette part des images. Pas d'écart-type : dans une compilation le
                        # score disparaît souvent (gros plans, ralentis) et l'écart-type explose (vu : 40)
CONTOUR = 40.0          # force de contour min d'un pixel de texte
RESSEMBLANCE_MIN = 0.5  # sous ça, le score n'est pas affiché à cette image (ralenti, gros plan TV)


@dataclass
class Score:
    x0: int
    y0: int
    x1: int
    y1: int
    modele: np.ndarray      # le score « moyen », en gris, pour savoir s'il est affiché


def trouver(images: list[np.ndarray]) -> Score | None:
    """`images` : des images prises sur au moins une minute autour du but (plusieurs plans)."""
    if len(images) < 10:
        return None
    h, w = images[0].shape[:2]
    hb = int(h * BANDE_HAUT)
    pile = np.stack([cv2.cvtColor(im[:hb], cv2.COLOR_BGR2GRAY).astype(np.float32) for im in images])
    if float(pile.std(axis=0).mean()) < 20:
        return None                      # toujours le même plan : impossible de séparer le score
    mediane = np.median(pile, axis=0)
    habituel = (np.abs(pile - mediane) < PROCHE).mean(axis=0)
    gx = cv2.Sobel(mediane, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(mediane, cv2.CV_32F, 0, 1)
    masque = ((habituel >= PRESENT) & (np.hypot(gx, gy) > CONTOUR)).astype(np.uint8) * 255
    # le chiffre du score et l'horloge changent : ils coupent le score en morceaux qu'on recolle
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((max(3, h // 30), max(3, w // 20)), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(masque)
    meilleur = None
    for i in range(1, n):
        x, y, bw, bh, aire = stats[i]
        if not (0.03 * h <= bh <= 0.15 * h and 0.06 * w <= bw <= 0.45 * w):
            continue
        if meilleur is None or aire > meilleur[4]:
            meilleur = (x, y, bw, bh, aire)
    if meilleur is None:
        return None
    x, y, bw, bh, _ = meilleur
    m = max(2, bh // 6)
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(w, x + bw + m), min(hb, y + bh + m)
    return Score(x0, y0, x1, y1, mediane[y0:y1, x0:x1])


def affiche(score: Score, frame: np.ndarray) -> bool:
    """Le score est-il à l'écran sur cette image (il disparaît pendant les ralentis TV) ?"""
    morceau = cv2.cvtColor(frame[score.y0:score.y1, score.x0:score.x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    a = morceau - morceau.mean()
    b = score.modele - score.modele.mean()
    corr = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
    return corr >= RESSEMBLANCE_MIN


class Incrusteur:
    """Recolle le score en haut au centre de la vidéo verticale. Quand le score n'est pas à
    l'écran (ralenti), on garde le dernier vu, pour qu'il ne clignote pas."""

    def __init__(self, score: Score, largeur_sortie: int, hauteur_sortie: int):
        self.score = score
        self.W, self.H = largeur_sortie, hauteur_sortie
        sw, sh = score.x1 - score.x0, score.y1 - score.y0
        self.echelle = min(0.55 * self.W / sw, 0.07 * self.H / sh)
        self.taille = (max(1, int(sw * self.echelle)), max(1, int(sh * self.echelle)))
        # sous la barre « Abonnements | Pour toi » de TikTok
        self.pos = ((self.W - self.taille[0]) // 2, int(0.09 * self.H))
        self.dernier = None

    def __call__(self, sortie: np.ndarray, source: np.ndarray, x_coupe: int, l_coupe: int, echelle: float) -> None:
        s = self.score
        if affiche(s, source):
            self.dernier = cv2.resize(source[s.y0:s.y1, s.x0:s.x1], self.taille, interpolation=cv2.INTER_CUBIC)
        # le score d'origine, s'il est en partie dans le cadre, est flouté pour ne pas l'avoir deux fois
        a, b = max(s.x0, x_coupe), min(s.x1, x_coupe + l_coupe)
        if b > a:
            xa, xb = int((a - x_coupe) * echelle), int((b - x_coupe) * echelle)
            ya, yb = int(s.y0 * echelle), int(s.y1 * echelle)
            zone = sortie[ya:yb, xa:xb]
            if zone.size:
                sortie[ya:yb, xa:xb] = cv2.GaussianBlur(zone, (0, 0), 12)
        if self.dernier is not None:
            x, y = self.pos
            w, h = self.taille
            sortie[y:y + h, x:x + w] = self.dernier

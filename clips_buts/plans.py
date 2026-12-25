"""Découpage d'un passage de vidéo en plans (changements de caméra) et type de chaque plan.

Les seuils de coupure franche viennent de clips-studio (video/cuts.py, Apache-2.0) :
une coupure change l'image en gris d'au moins 18 (sur 255), au moins 3 fois plus que
le mouvement normal juste avant, et les couleurs d'au moins 0,2 ; ou bien un très gros
changement (40 en gris, 0,3 en couleur) quel que soit le mouvement d'avant.
"""

from dataclasses import dataclass

import cv2
import numpy as np

COUPE_GRIS = 18.0
COUPE_RATIO = 3.0
COUPE_COULEUR = 0.20
COUPE_GRIS_FORT = 40.0
COUPE_COULEUR_FORTE = 0.30
BASE_MIN = 2.0          # le bruit d'une image fixe n'est pas une coupure
FENETRE_BASE = 8        # images avant pour mesurer le mouvement normal
PLAN_MIN = 0.4          # s : un plan plus court est une transition (logo, volet de ralenti)
FLASH_MAX = 3           # images : un flash d'appareil photo revient vite à l'image d'avant
FONDU_DEMI = 3          # images de chaque côté pour voir un fondu
FONDU_GRIS = 20.0
FONDU_COULEUR = 0.30

VERT_MIN = np.array([35, 60, 40], np.uint8)
VERT_MAX = np.array([85, 255, 255], np.uint8)


@dataclass
class Plan:
    debut: float        # secondes dans la vidéo source
    fin: float
    type: str           # "jeu" (plan large/moyen sur la pelouse), "gros_plan", "public", "transition"
    vert: float         # part de pelouse dans l'image
    vert_centre: float  # part de pelouse au centre (un joueur en gros plan la cache)

    @property
    def duree(self) -> float:
        return self.fin - self.debut


@dataclass
class Image:
    t: float
    gris: np.ndarray      # vignette 64x36
    hist: np.ndarray      # histogramme teinte x saturation
    vert: float
    vert_centre: float


def mesurer(cap: cv2.VideoCapture, debut: float, fin: float) -> list[Image]:
    """Toutes les images entre debut et fin, réduites à ce qu'il faut pour trouver les plans."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(debut * fps)))
    images = []
    while True:
        index = cap.get(cv2.CAP_PROP_POS_FRAMES)
        ok, frame = cap.read()
        if not ok:
            break
        t = index / fps
        if t > fin:
            break
        petit = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(petit, cv2.COLOR_BGR2HSV)
        vert = cv2.inRange(hsv, VERT_MIN, VERT_MAX)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        images.append(Image(
            t=t,
            gris=cv2.resize(cv2.cvtColor(petit, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32),
            hist=hist,
            vert=float(vert.mean() / 255),
            vert_centre=float(vert[27:81, 48:112].mean() / 255),
        ))
    return images


def _coul(a: Image, b: Image) -> float:
    return float(cv2.compareHist(a.hist, b.hist, cv2.HISTCMP_BHATTACHARYYA))


def fondus(images: list[Image]) -> list[int]:
    """Changements de plan en fondu court (les compilations TikTok/YouTube en mettent partout) :
    d'une image à la suivante rien ne dépasse le seuil, mais entre 3 images avant et 3 images
    après, les couleurs ont changé. Un mouvement de caméra garde les mêmes couleurs."""
    d = FONDU_DEMI
    score = [0.0] * len(images)
    for i in range(d, len(images) - d):
        a, b = images[i - d], images[i + d]
        if float(np.abs(b.gris - a.gris).mean()) >= FONDU_GRIS:
            score[i] = _coul(a, b)
    trouves = []
    for i in range(d, len(images) - d):
        s = score[i]
        voisins = score[max(0, i - 2 * d):i + 2 * d + 1]
        if s >= FONDU_COULEUR and s == max(voisins):
            # l'image de bascule : celle où la couleur change le plus d'une image à l'autre
            j = max(range(i - d + 1, i + d + 1), key=lambda k: _coul(images[k - 1], images[k]))
            trouves.append(j)
    return trouves


def coupures(images: list[Image]) -> list[int]:
    """Index des images qui commencent un nouveau plan : coupures franches et fondus."""
    franches = _franches(images)
    toutes = sorted(set(franches) | set(fondus(images)))
    # deux détections à moins de 0,3 s l'une de l'autre sont le même changement
    fps_approx = 1 / max(1e-6, images[1].t - images[0].t) if len(images) > 1 else 25
    ecart = max(1, round(0.3 * fps_approx))
    gardees = []
    for i in toutes:
        if gardees and i - gardees[-1] < ecart:
            if i in franches and gardees[-1] not in franches:
                gardees[-1] = i
            continue
        gardees.append(i)
    return gardees


def _franches(images: list[Image]) -> list[int]:
    diffs = [0.0]
    for a, b in zip(images, images[1:]):
        diffs.append(float(np.abs(b.gris - a.gris).mean()))
    trouvees = []
    for i in range(1, len(images)):
        g = diffs[i]
        if g < COUPE_GRIS:
            continue
        avant = diffs[max(1, i - FENETRE_BASE):i]
        base = max(BASE_MIN, float(np.median(avant)) if avant else BASE_MIN)
        coul = cv2.compareHist(images[i - 1].hist, images[i].hist, cv2.HISTCMP_BHATTACHARYYA)
        franche = g >= COUPE_GRIS and g >= COUPE_RATIO * base and coul >= COUPE_COULEUR
        forte = g >= COUPE_GRIS_FORT and coul >= COUPE_COULEUR_FORTE
        if not (franche or forte):
            continue
        # un flash : l'image revient à celle d'avant en quelques images
        retour = images[i + 1:i + 1 + FLASH_MAX]
        if any(float(np.abs(r.gris - images[i - 1].gris).mean()) < g * 0.3 for r in retour):
            continue
        trouvees.append(i)
    return trouvees


def type_de_plan(images: list[Image]) -> tuple[str, float, float]:
    vert = float(np.median([im.vert for im in images]))
    centre = float(np.median([im.vert_centre for im in images]))
    if vert < 0.20:
        t = "public"            # tribunes, banc, célébration serrée
    elif vert > 0.35 and centre > 0.45:
        t = "jeu"               # on voit la pelouse partout, joueurs petits
    else:
        t = "gros_plan"         # un joueur cache le centre de l'image
    return t, vert, centre


GRAND_JOUEUR = 0.70     # une personne aussi haute (part de l image) = gros plan, même sur fond de pelouse
                        # (mesuré : action filmée de près 0,45-0,54 ; arbitre, joueur qui célèbre 0,83-0,95)


def decouper(cap: cv2.VideoCapture, debut: float, fin: float, detecteur=None) -> list[Plan]:
    """Les plans entre debut et fin. Avec un `detecteur` (cadrage.Detecteur), un plan « jeu »
    où quelqu'un est grand à l'écran devient « gros_plan » : l'arbitre ou un joueur filmé de
    près sur fond de pelouse a beaucoup de vert autour de lui."""
    images = mesurer(cap, debut, fin)
    if not images:
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    bornes = [0] + coupures(images) + [len(images)]
    plans = []
    for a, b in zip(bornes, bornes[1:]):
        if b <= a:
            continue
        morceau = images[a:b]
        t0, t1 = morceau[0].t, morceau[-1].t + 1 / fps
        if t1 - t0 < PLAN_MIN:
            plans.append(Plan(t0, t1, "transition", 0.0, 0.0))
        else:
            plans.append(Plan(t0, t1, *type_de_plan(morceau)))
    if detecteur is not None:
        for p in plans:
            if p.type == "jeu" and _grand_joueur(cap, detecteur, (p.debut + p.fin) / 2):
                p.type = "gros_plan"
    return plans


def _grand_joueur(cap: cv2.VideoCapture, detecteur, t: float) -> bool:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        return False
    _, personnes = detecteur(frame)
    return any(h >= GRAND_JOUEUR for _, _, _, h in personnes)

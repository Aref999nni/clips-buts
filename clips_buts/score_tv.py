"""Lire le score affiché par la télé tout au long du match et trouver quand il change.

La lecture de texte (RapidOCR) prend environ 1 s par image sur le processeur : la faire
chaque seconde d'un match de 90 min prendrait 1 h 30. Donc on lit le score une fois, on
retient où sont les deux chiffres, puis chaque seconde on compare juste ces deux petits
morceaux d'image à ceux de la dernière lecture. On ne relit le texte que s'ils ont changé.

Comme clips-studio (sports/soccer/scoreboard.py), un nouveau score n'est accepté que s'il est
lu deux fois de suite et qu'il augmente (un score qui baisse est une erreur de lecture).
"""

import re
from dataclasses import dataclass

import cv2
import numpy as np

from clips_buts import incrustation

AGRANDIR = 3            # l'OCR lit mieux le petit score agrandi
CHIFFRE_PAREIL = 0.85   # ressemblance au-dessus de laquelle un chiffre n'a pas changé
HORLOGE = re.compile(r"\d{1,3}[:.]\d{2}")
SCORE_LIGNE = re.compile(r"^\D{0,2}(\d{1,2})\s*\D{1,3}?\s*(\d{1,2})\D{0,2}$")   # « 4.0 », « 0·0 », « 2 - 1 »


@dataclass
class Lecture:
    t: float
    score: tuple[int, int]
    boites: list            # [(x0, y0, x1, y1)] des deux chiffres, en pixels de l'image source


@dataclass
class ChangementScore:
    t: float                # première seconde où le nouveau score est lu
    avant: tuple[int, int]
    apres: tuple[int, int]
    equipe: int             # 0 = équipe de gauche / du haut, 1 = l'autre


class LecteurScore:
    def __init__(self, score: incrustation.Score):
        from rapidocr_onnxruntime import RapidOCR
        self.ocr = RapidOCR()
        self.s = score

    def lire(self, frame: np.ndarray, t: float) -> Lecture | None:
        s = self.s
        crop = cv2.resize(frame[s.y0:s.y1, s.x0:s.x1], None, fx=AGRANDIR, fy=AGRANDIR,
                          interpolation=cv2.INTER_CUBIC)
        res, _ = self.ocr(crop, use_cls=False)
        nombres = []
        for boite, texte, conf in res or []:
            texte = texte.strip()
            if HORLOGE.fullmatch(texte) or not texte.isdigit() or len(texte) > 2 or conf < 0.6:
                continue
            xs, ys = [p[0] for p in boite], [p[1] for p in boite]
            nombres.append((int(texte), float(conf), min(xs), min(ys), max(xs), max(ys)))
        if len(nombres) < 2:
            return self._entre_equipes(crop, res or [], t)
        # les deux chiffres du score sont alignés : même colonne (score l'un sous l'autre)
        # ou même ligne (« ARS 2 - 3 RMA ») ; un chiffre lu dans un logo ne l'est pas
        meilleur = None
        for i in range(len(nombres)):
            for j in range(i + 1, len(nombres)):
                a, b = nombres[i], nombres[j]
                h = max(a[5] - a[3], b[5] - b[3], 1)
                dx = abs((a[2] + a[4]) - (b[2] + b[4])) / 2
                dy = abs((a[3] + a[5]) - (b[3] + b[5])) / 2
                alignement = min(dx, dy) / h
                if alignement > 0.5:
                    continue
                cle = (alignement, -(a[1] + b[1]))
                if meilleur is None or cle < meilleur[0]:
                    vertical = dx < dy
                    premier, second = sorted([a, b], key=lambda n: n[3] if vertical else n[2])
                    meilleur = (cle, premier, second)
        if meilleur is None:
            return self._entre_equipes(crop, res or [], t)
        _, a, b = meilleur
        boites = [(s.x0 + int(n[2] / AGRANDIR), s.y0 + int(n[3] / AGRANDIR),
                   s.x0 + int(np.ceil(n[4] / AGRANDIR)), s.y0 + int(np.ceil(n[5] / AGRANDIR))) for n in (a, b)]
        return Lecture(t, (a[0], b[0]), boites)


    def _entre_equipes(self, crop: np.ndarray, res: list, t: float) -> Lecture | None:
        """Score sur une ligne, « FCB 4 - 0 RMA » : la lecture de toute l'image rate souvent
        « 4 - 0 » (vu : « 山 » à la place du 4, le 0 oublié). On relit seulement la zone entre
        les deux noms d'équipe, comme une seule ligne : « 4.0 », « 0·0 »..."""
        equipes = [r for r in res if r[1].isascii() and r[1].isalpha() and 2 <= len(r[1]) <= 4]
        if len(equipes) < 2:
            return None
        a, b = sorted(equipes, key=lambda r: min(p[0] for p in r[0]))[:2]
        x0, x1 = int(max(p[0] for p in a[0])), int(min(p[0] for p in b[0]))
        y0 = int(min(p[1] for p in a[0] + b[0]))
        y1 = int(max(p[1] for p in a[0] + b[0]))
        if x1 - x0 < 10:
            return None
        milieu = crop[max(0, y0 - 4):y1 + 4, max(0, x0 - 2):x1 + 2]
        lu, _ = self.ocr(milieu, use_det=False, use_cls=False)
        texte = lu[0][0] if lu else ""
        m = SCORE_LIGNE.search(texte)
        if not m:
            return None
        s = self.s
        gx0, gx1 = s.x0 + x0 // AGRANDIR, s.x0 + x1 // AGRANDIR
        gy0, gy1 = s.y0 + y0 // AGRANDIR, s.y0 + -(-y1 // AGRANDIR)
        moitie = (gx0 + gx1) // 2
        return Lecture(t, (int(m.group(1)), int(m.group(2))), [(gx0, gy0, moitie, gy1), (moitie, gy0, gx1, gy1)])


def _morceaux(frame: np.ndarray, boites: list) -> list[np.ndarray]:
    return [cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) for x0, y0, x1, y1 in boites]


def _pareil(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.size == 0:
        return False
    a, b = a - a.mean(), b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-3 or nb < 1e-3:
        return bool(np.abs(a - b).mean() < 10)
    return float((a * b).sum() / (na * nb)) >= CHIFFRE_PAREIL


def suivre(cap: cv2.VideoCapture, score: incrustation.Score, pas: float = 1.0,
           journal=None) -> tuple[list[ChangementScore], dict]:
    """Les changements de score sur toute la vidéo."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duree = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    lecteur = LecteurScore(score)
    actuel: Lecture | None = None       # dernier score confirmé
    candidat: Lecture | None = None     # nouveau score lu une fois, à confirmer
    reference = None                    # les deux chiffres tels qu'ils étaient au dernier score lu
    changements, stats = [], {"secondes": 0, "lectures_ocr": 0, "score_cache": 0}
    t = 0.0
    while t < duree:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, frame = cap.read()
        if not ok:
            break
        stats["secondes"] += 1
        if not incrustation.affiche(score, frame):
            stats["score_cache"] += 1
            t += pas
            continue
        boites = (candidat or actuel).boites if (candidat or actuel) else None
        if boites and reference is not None and all(_pareil(m, r) for m, r in zip(_morceaux(frame, boites), reference)):
            if candidat is not None:            # le nouveau score est toujours là : confirmé
                if actuel is None or _augmente(actuel.score, candidat.score):
                    if actuel is not None:
                        equipe = 0 if candidat.score[0] > actuel.score[0] else 1
                        changements.append(ChangementScore(candidat.t, actuel.score, candidat.score, equipe))
                        if journal:
                            journal(f"   score {actuel.score[0]}-{actuel.score[1]} -> "
                                    f"{candidat.score[0]}-{candidat.score[1]} à {candidat.t:.0f} s")
                    actuel = candidat
                candidat = None
            t += pas
            continue
        lecture = lecteur.lire(frame, t)
        stats["lectures_ocr"] += 1
        if lecture is not None:
            if actuel is not None and lecture.score == actuel.score:
                candidat = None
                actuel = Lecture(actuel.t, actuel.score, lecture.boites)
            elif candidat is not None and lecture.score == candidat.score:
                if actuel is None or _augmente(actuel.score, lecture.score):
                    if actuel is not None:
                        equipe = 0 if lecture.score[0] > actuel.score[0] else 1
                        changements.append(ChangementScore(candidat.t, actuel.score, lecture.score, equipe))
                        if journal:
                            journal(f"   score {actuel.score[0]}-{actuel.score[1]} -> "
                                    f"{lecture.score[0]}-{lecture.score[1]} à {candidat.t:.0f} s")
                    actuel = Lecture(candidat.t, lecture.score, lecture.boites)
                candidat = None
            else:
                candidat = lecture
            reference = _morceaux(frame, lecture.boites)
        t += pas
    stats["score_final"] = actuel.score if actuel else None
    return changements, stats


def _augmente(avant: tuple[int, int], apres: tuple[int, int]) -> bool:
    return apres[0] >= avant[0] and apres[1] >= avant[1] and sum(apres) > sum(avant) and sum(apres) - sum(avant) <= 2

"""Trouver les buts tout seul : le score TV dit QU'il y a eu un but, l'image et le son disent QUAND.

1. Le score affiché change (score_tv.py). Il change en retard : 3 à 15 s après le but sur la
   vidéo de test, parfois plus d'une minute après (vérification VAR).
2. Dans la minute d'avant, on cherche les moments où un plan de jeu laisse place à des gros
   plans ou au public : la célébration commence. Le but est juste avant.
3. S'il y en a plusieurs (une occasion ratée, un arrêt), on écarte les ralentis et on prend le
   plus proche du changement de score, sauf si un plus ancien est nettement plus bruyant.
"""

import subprocess
from dataclasses import dataclass

import cv2
import imageio_ffmpeg
import numpy as np

from clips_buts import incrustation, score_tv
from clips_buts.plans import Plan, decouper, mesurer

AVANT_CHANGEMENT = 75.0     # s avant le changement de score où chercher le but (VAR comprise)
JEU_MIN = 2.0               # s : le plan avant la célébration doit être un vrai plan de jeu
AVANCE_BUT = 0.8            # s : le but est un peu avant le passage à la célébration
POIDS_SON = 1.0             # par écart-type du pic de son (cri du public, commentateur)
POIDS_RECENT = 0.1          # par seconde : le but le plus proche du changement de score est favorisé
                            # (sur la vidéo de test c'était toujours le dernier candidat) ; un plus
                            # ancien doit être nettement plus bruyant (1 écart-type pour 10 s)
RALENTI_PAREIL = 0.85       # un plan de jeu qui ressemble à ce point à des images d'avant est un ralenti


@dataclass
class But:
    t: float                    # moment estimé où le ballon entre
    changement: score_tv.ChangementScore
    raison: str


def son_par_dixieme(source: str) -> np.ndarray:
    """Volume (dB) de la piste son, par tranche de 0,1 s."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", source, "-vn", "-ac", "1", "-ar", "8000",
           "-f", "s16le", "-"]
    brut = subprocess.run(cmd, capture_output=True, check=True).stdout
    a = np.frombuffer(brut, np.int16).astype(np.float32) / 32768
    pas = 800
    n = len(a) // pas
    if n == 0:
        return np.zeros(1)
    return 20 * np.log10(np.sqrt((a[:n * pas].reshape(n, pas) ** 2).mean(1)) + 1e-5)


def _normaliser(g: np.ndarray) -> np.ndarray:
    g = g - g.mean()
    return (g / (np.linalg.norm(g) + 1e-6)).ravel()


def _est_un_ralenti(cap: cv2.VideoCapture, p: Plan, lo: float) -> bool:
    """Le plan remontre des images déjà vues plus tôt (même caméra) : c'est un ralenti."""
    if p.debut - lo < 3:
        return False
    plan = [_normaliser(im.gris) for im in mesurer(cap, p.debut, p.fin)[::5]]
    avant = [_normaliser(im.gris) for im in mesurer(cap, lo, p.debut - 1)[::3]]
    if not plan or not avant:
        return False
    return float((np.stack(plan) @ np.stack(avant).T).max()) >= RALENTI_PAREIL


def dater(cap: cv2.VideoCapture, son: np.ndarray, ch: score_tv.ChangementScore, detecteur,
          depuis: float = 0.0) -> But:
    """`depuis` : le changement de score précédent ; le but est forcément après."""
    lo = max(0.0, ch.t - AVANT_CHANGEMENT, depuis + 1)
    plans = decouper(cap, lo, ch.t + 1, detecteur)
    fenetre = son[int(lo * 10):int(ch.t * 10)]
    ref, ecart = (float(np.median(fenetre)), float(fenetre.std()) + 1e-3) if len(fenetre) else (0.0, 1.0)
    meilleur = None
    for k in range(len(plans) - 1):
        p, q = plans[k], plans[k + 1]
        if p.type != "jeu" or p.duree < JEU_MIN or q.type == "jeu":
            continue
        if _est_un_ralenti(cap, p, lo):
            continue
        b = q.debut
        morceau = son[int((b - 1) * 10):int((b + 3) * 10)]
        pic = (float(morceau.max()) - ref) / ecart if len(morceau) else 0.0
        note = POIDS_SON * pic - POIDS_RECENT * (ch.t - b)
        if meilleur is None or note > meilleur[0]:
            meilleur = (note, b, f"fin du plan de jeu à {b:.1f} s, pic de son {pic:+.1f}")
    if meilleur is None:
        return But(max(0.0, ch.t - 5), ch, "pas de passage jeu -> célébration trouvé : 5 s avant le changement de score")
    return But(max(0.0, meilleur[1] - AVANCE_BUT), ch, meilleur[2])


def trouver_score(cap: cv2.VideoCapture) -> incrustation.Score | None:
    """Où est le score TV, d'après 60 images prises sur toute la vidéo."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duree = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    images = []
    for t in np.linspace(min(5.0, duree / 10), duree - min(5.0, duree / 10), 60):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, im = cap.read()
        if ok:
            images.append(im)
    return incrustation.trouver(images)


def trouver_buts(source: str, cap: cv2.VideoCapture, detecteur, journal=print,
                 score: incrustation.Score | None = None) -> list[But]:
    score = score or trouver_score(cap)
    if score is None:
        journal("Pas de score TV à l'écran : détection automatique impossible pour l'instant "
                "(il faut donner les buts avec --buts).")
        return []
    journal("Lecture du score TV...")
    changements, stats = score_tv.suivre(cap, score, journal=journal)
    journal(f"   {stats['lectures_ocr']} lectures de texte, score final {stats['score_final']}")
    son = son_par_dixieme(source)
    buts = []
    depuis = 0.0
    for ch in changements:
        but = dater(cap, son, ch, detecteur, depuis)
        depuis = ch.t
        journal(f"   but {ch.apres[0]}-{ch.apres[1]} : {but.t:.1f} s ({but.raison})")
        buts.append(but)
    return buts

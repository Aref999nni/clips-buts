"""Rires (et applaudissements) dans le son, avec PANNs (Cnn14, entraîné sur AudioSet, licence MIT).

Pourquoi : Whisper n'écrit presque jamais les rires, et c'est le meilleur signe d'un moment drôle.
Sur l'émission Müller/Henry, les rires tombent juste après 4 des 5 meilleurs moments.
Le modèle (~320 Mo) est dans %USERPROFILE%\\panns_data ; le résultat est gardé dans `<vidéo>.rires.json`.
"""

import json
import os
import subprocess

import numpy as np

from clips_buts.rendu import ffmpeg

TAUX = 32000
RIRES = ["Laughter", "Giggle", "Belly laugh", "Chuckle, chortle", "Snicker"]
APPLAUDISSEMENTS = ["Applause", "Cheering"]
SEUIL_RIRE = 0.20        # rire probable dans la seconde (vu : 0,21-0,34 sur de vrais rires, < 0,12 sinon)
FUSION_S = 4.0           # deux pics plus proches que ça = le même rire


def _cache(video: str) -> str:
    return os.path.splitext(video)[0] + ".rires.json"


def par_seconde(video: str, journal=print) -> dict:
    """{"rire": [score par seconde], "applaudissement": [...]}"""
    cache = _cache(video)
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    journal("Écoute des rires et applaudissements (PANNs)...")
    brut = subprocess.run([ffmpeg(), "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", str(TAUX),
                           "-f", "f32le", "-"], capture_output=True, check=True).stdout
    son = np.frombuffer(brut, np.float32)
    from panns_inference import SoundEventDetection, labels
    sed = SoundEventDetection(checkpoint_path=None, device="cpu")
    i_rire = [labels.index(x) for x in RIRES if x in labels]
    i_appl = [labels.index(x) for x in APPLAUDISSEMENTS if x in labels]
    secondes = int(len(son) / TAUX)
    rire, appl = np.zeros(secondes), np.zeros(secondes)
    pas = TAUX * 60
    for d in range(0, len(son), pas):
        morceau = son[d:d + pas]
        if len(morceau) < TAUX:
            break
        images = sed.inference(morceau[None])[0]          # (images, 527)
        par_s = images.shape[0] / (len(morceau) / TAUX)
        for s in range(int(len(morceau) / TAUX)):
            g = d // TAUX + s
            if g >= secondes:
                break
            bloc = images[int(s * par_s):max(int((s + 1) * par_s), int(s * par_s) + 1)]
            rire[g] = bloc[:, i_rire].max()
            appl[g] = bloc[:, i_appl].max()
    res = {"rire": [round(float(x), 3) for x in rire], "applaudissement": [round(float(x), 3) for x in appl]}
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(res, f)
    return res


def pics(scores: list[float], seuil: float = SEUIL_RIRE) -> list[tuple[float, float]]:
    """[(instant en s, force)] des rires, un par rire."""
    sortie: list[tuple[float, float]] = []
    for s, v in enumerate(scores):
        if v < seuil:
            continue
        if sortie and s - sortie[-1][0] <= FUSION_S:
            if v > sortie[-1][1]:
                sortie[-1] = (float(s), v)
        else:
            sortie.append((float(s), v))
    return sortie

"""Clips de buts prêts pour TikTok / Instagram (1080x1920) à partir d'un match.

Sans --buts, les buts sont trouvés tout seuls grâce au score affiché par la télé :
  python clips_buts.py --video match.mp4 --sortie clips
--video accepte aussi un lien (YouTube...) : le match est téléchargé en 1080p max :
  python clips_buts.py --video "https://www.youtube.com/watch?v=..." --sortie clips
Avec --buts, on donne les moments où le ballon entre (si la vidéo n'a pas de score à l'écran) :
  python clips_buts.py --video match.mp4 --buts 1:32,4:51 --sortie clips
"""

import os
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")   # cache les avertissements du décodeur (« mmco: unref short failure »), sans effet sur la vidéo

import argparse
import json
import os
import sys

import cv2

from clips_buts.buts import trouver_buts, trouver_score
from clips_buts.coupe import couper
from clips_buts.cadrage import Detecteur
from clips_buts.rendu import rendre, rendre_vertical
from clips_buts.telechargement import est_un_lien, telecharger


def secondes(texte: str) -> float:
    morceaux = [float(x) for x in texte.strip().split(":")]
    t = 0.0
    for m in morceaux:
        t = t * 60 + m
    return t


def mmss(t: float) -> str:
    dixiemes = round(t * 10)
    return f"{dixiemes // 600:02d}:{dixiemes % 600 / 10:04.1f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="fichier vidéo ou lien YouTube")
    p.add_argument("--telechargements", default="telechargements",
                   help="dossier où garder les matchs téléchargés (pas retéléchargés la fois suivante)")
    p.add_argument("--buts", help="moments où le ballon entre, ex. 1:32,4:51.5 (sinon : détection automatique)")
    p.add_argument("--sortie", default="clips")
    p.add_argument("--sans-ralenti", action="store_true")
    p.add_argument("--format", choices=["vertical", "horizontal"], default="vertical",
                   help="vertical = 1080x1920 pour TikTok/Instagram (défaut), horizontal = 16:9 d'origine")
    p.add_argument("--sans-score", action="store_true", help="ne pas recoller le score TV en haut")
    p.add_argument("--modele", default="yolo11s.pt", help="détecteur (yolo11s voit le ballon 2x plus souvent que yolo11n)")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if est_un_lien(a.video):
        a.video = telecharger(a.video, a.telechargements)
    detecteur = Detecteur(a.modele)

    os.makedirs(a.sortie, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    duree = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25.0)
    score = trouver_score(cap)
    if a.buts:
        moments = [(secondes(x), None) for x in a.buts.split(",")]
    else:
        print("Détection automatique des buts")
        moments = [(b.t, b) for b in trouver_buts(a.video, cap, detecteur, score=score)]
        if not moments:
            print("Aucun but trouvé.")
    resume = []
    for n, (but, trouve) in enumerate(moments, 1):
        c = couper(cap, but, duree, ralenti=not a.sans_ralenti, detecteur=detecteur, score=score)
        nom = os.path.join(a.sortie, f"but_{n:02d}_{mmss(but).replace(':', 'm').replace('.', 's')}.mp4")
        infos = {}
        if a.format == "horizontal":
            rendre(a.video, c, nom)
        else:
            infos = rendre_vertical(a.video, c, nom, detecteur, score=not a.sans_score)
        print(f"But {n} à {mmss(but)} -> {nom} ({c.duree:.1f} s)")
        if infos:
            print(f"   ballon vu sur {infos['ballon_vu']} échantillons, score TV : "
                  f"{'recollé en haut' if infos['score'] else 'non trouvé'}")
        for m in c.morceaux:
            print(f"   {m.nom:8s} {mmss(m.debut)} -> {mmss(m.fin)}")
        for r in c.raisons:
            print(f"   . {r}")
        resume.append({
            "but": but, "fichier": nom, "duree": round(c.duree, 2),
            "morceaux": [vars(m) for m in c.morceaux],
            "plans": [{"debut": round(pl.debut, 2), "fin": round(pl.fin, 2), "type": pl.type} for pl in c.plans],
            "raisons": c.raisons,
            "cadrage": infos,
            "detection": None if trouve is None else {
                "score_avant": trouve.changement.avant, "score_apres": trouve.changement.apres,
                "score_change_a": trouve.changement.t, "raison": trouve.raison},
        })
    with open(os.path.join(a.sortie, "clips.json"), "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

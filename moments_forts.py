"""Moments forts d'une interview, d'une conférence de presse ou d'un stream, en clips verticaux sous-titrés.

    python moments_forts.py --video "https://www.youtube.com/watch?v=..." --nombre 5

Étapes : téléchargement -> transcription (Whisper, local) -> choix des moments (IA locale Ollama)
-> cadrage sur la personne qui parle + sous-titres mot par mot -> clips 1080x1920 prêts à publier.
Il faut que l'application Ollama tourne, avec le modèle qwen3:4b (`ollama pull qwen3:4b`).
"""

import os
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")   # cache les avertissements du décodeur (« mmco: unref short failure »), sans effet sur la vidéo

import argparse
import json
import os
import sys

from clips_buts import moments as M
from clips_buts.cadrage import Detecteur
from clips_buts.rendu_interview import rendre_moment
from clips_buts.sons import par_seconde
from clips_buts.telechargement import est_un_lien, telecharger
from clips_buts.transcription import transcrire

LANGUES_DROITE_A_GAUCHE = {"ar", "fa", "ur", "he", "yi", "ps"}


def mmss(t: float) -> str:
    t = round(t, 1)
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="fichier vidéo ou lien YouTube")
    p.add_argument("--telechargements", default="telechargements")
    p.add_argument("--nombre", type=int, default=5, help="nombre de clips voulus")
    p.add_argument("--sortie", default="moments")
    p.add_argument("--langue", default=None, help="langue parlée (fr, en, ar...) ; sinon devinée")
    p.add_argument("--whisper", default="small", help="taille du modèle Whisper : base, small, medium")
    p.add_argument("--ia", default=M.MODELE_IA, help="modèle Ollama qui choisit les moments")
    p.add_argument("--sans-sous-titres", action="store_true")
    p.add_argument("--sans-titre", action="store_true")
    p.add_argument("--sans-rires", action="store_true", help="ne pas utiliser la détection des rires")
    a = p.parse_args()

    video = telecharger(a.video, a.telechargements) if est_un_lien(a.video) else a.video
    if not os.path.exists(video):
        sys.exit(f"Vidéo introuvable : « {a.video} ». Donne un lien YouTube complet (https://www.youtube.com/watch?v=...) "
                 "ou le chemin d'un fichier vidéo sur ton PC.")
    phrases, langue = transcrire(video, a.whisper, a.langue)
    sous_titres = not a.sans_sous_titres
    if sous_titres and langue in LANGUES_DROITE_A_GAUCHE:
        print(f"Langue {langue} : les sous-titres de droite à gauche ne sont pas encore gérés, clips sans sous-titres.")
        sous_titres = False

    print(f"Choix des {a.nombre} meilleurs moments par l'IA ({a.ia})...")
    rires = None
    if not a.sans_rires:
        try:
            rires = par_seconde(video)["rire"]
        except Exception as e:          # modèle absent, son illisible... : on fait sans
            print(f"   rires non détectés ({e}) : choix par l'IA seule")
    moments = M.choisir(phrases, a.nombre, a.ia, rires=rires)
    if not moments:
        print("Aucun moment trouvé.")
        return
    os.makedirs(a.sortie, exist_ok=True)
    detecteur = Detecteur(taille=640)
    resume = []
    for k, mo in enumerate(moments, 1):
        debut = max(0.0, mo.phrases[0].mots[0].debut - 0.2)
        fin = max(mo.fin, mo.phrases[-1].mots[-1].fin + 0.5)      # mo.fin peut inclure le rire qui suit
        mots = [m for ph in mo.phrases for m in ph.mots]            # sous-titres : seulement ce moment
        nom = os.path.join(a.sortie, f"moment_{k:02d}_{mmss(debut).replace(':', 'm').replace('.', 's')}.mp4")
        print(f"Moment {k} : {mmss(debut)} -> {mmss(fin)} ({fin - debut:.0f} s), rang {mo.note} : « {mo.titre} »")
        print(f"   {mo.pourquoi}")
        infos = rendre_moment(video, debut, fin, mots, "" if a.sans_titre else mo.titre, nom, detecteur, sous_titres)
        print(f"   -> {nom} ({infos['plans']} plans, image entière {infos['image_entiere'] * 100:.0f} % du temps)")
        resume.append({"fichier": nom, "debut": round(debut, 2), "fin": round(fin, 2), "titre": mo.titre,
                       "rang": mo.note, "pourquoi": mo.pourquoi,
                       "texte": " ".join(ph.texte for ph in mo.phrases), "cadrage": infos["cadrage"]})
    with open(os.path.join(a.sortie, "moments.json"), "w", encoding="utf-8") as f:
        json.dump({"video": video, "langue": langue, "moments": resume}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

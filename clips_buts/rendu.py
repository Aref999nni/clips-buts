"""Fabrication du fichier vidéo d'un clip avec ffmpeg (celui fourni par imageio-ffmpeg)."""

import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from clips_buts import cadrage, incrustation
from clips_buts.coupe import Coupe

LARGEUR, HAUTEUR = 1080, 1920
ENCODAGE = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart"]


def ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def rendre(source: str, coupe: Coupe, sortie: str) -> None:
    """Les morceaux du clip mis bout à bout. H.264 + AAC 48 kHz (ce que TikTok et Instagram
    attendent ; l'exemple de clips-studio sortait en 96 kHz)."""
    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y"]
    for m in coupe.morceaux:
        cmd += ["-ss", f"{m.debut:.3f}", "-t", f"{m.fin - m.debut:.3f}", "-i", source]
    n = len(coupe.morceaux)
    entrees = "".join(f"[{i}:v:0][{i}:a:0]" for i in range(n))
    filtre = f"{entrees}concat=n={n}:v=1:a=1[v][a]"
    cmd += ["-filter_complex", filtre, "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", sortie]
    subprocess.run(cmd, check=True)


def _images(cap: cv2.VideoCapture, debut: float, fin: float):
    """(t, image) pour chaque image entre debut et fin."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    i0, i1 = round(debut * fps), round(fin * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    for i in range(i0, i1):
        ok, frame = cap.read()
        if not ok:
            return
        yield i / fps, frame


def _trouver_score(cap: cv2.VideoCapture, but: float, duree: float) -> incrustation.Score | None:
    images = []
    for t in np.linspace(max(0.0, but - 60), min(duree - 0.1, but + 60), 40):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, im = cap.read()
        if ok:
            images.append(im)
    return incrustation.trouver(images)


def rendre_vertical(source: str, coupe: Coupe, sortie: str, detecteur: cadrage.Detecteur,
                    score: bool = True) -> dict:
    """Le clip en 1080x1920 : cadre qui suit l'action (cadrage.py), score recollé en haut."""
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duree = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    l_coupe = min(W, int(round(H * 9 / 16)))
    largeur = l_coupe / W

    # 1er passage : ballon et joueurs, 5 fois par seconde
    pas = max(1, round(fps / cadrage.ECHANTILLONS_PAR_S))
    echantillons = []
    for m in coupe.morceaux:
        for n, (t, frame) in enumerate(_images(cap, m.debut, m.fin)):
            if n % pas:
                continue
            i, p = cadrage.plan_de(coupe.plans, t)
            ballons, personnes = detecteur(frame)
            echantillons.append(cadrage.Echantillon(t, i, p.type if p else "jeu", ballons, personnes))
    chemin = cadrage.chemin(echantillons, largeur)

    s = _trouver_score(cap, coupe.but, duree) if score else None
    incrusteur = incrustation.Incrusteur(s, LARGEUR, HAUTEUR) if s else None

    # 2e passage : découpe, agrandissement, score, envoi à ffmpeg
    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{LARGEUR}x{HAUTEUR}", "-r", f"{fps}", "-i", "-"]
    for m in coupe.morceaux:
        cmd += ["-ss", f"{m.debut:.3f}", "-t", f"{m.fin - m.debut:.3f}", "-i", source]
    n = len(coupe.morceaux)
    audio = "".join(f"[{i + 1}:a:0]" for i in range(n)) + f"concat=n={n}:v=0:a=1[a]"
    cmd += ["-filter_complex", audio, "-map", "0:v", "-map", "[a]", *ENCODAGE, sortie]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    echelle = HAUTEUR / H
    try:
        for m in coupe.morceaux:
            for t, frame in _images(cap, m.debut, m.fin):
                i, _ = cadrage.plan_de(coupe.plans, t)
                cx = cadrage.centre_a(chemin, t, i)
                x0 = int(round(min(max(cx * W - l_coupe / 2, 0), W - l_coupe)))
                image = cv2.resize(frame[:, x0:x0 + l_coupe], (LARGEUR, HAUTEUR), interpolation=cv2.INTER_CUBIC)
                if incrusteur:
                    incrusteur(image, frame, x0, l_coupe, echelle)
                proc.stdin.write(image.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg a échoué ({proc.returncode})")
    vus = sum(1 for e in echantillons if e.ballons)
    return {"ballon_vu": f"{vus}/{len(echantillons)}", "score": None if s is None else [int(s.x0), int(s.y0), int(s.x1), int(s.y1)],
            "chemin": [(round(t, 2), p, round(x, 3)) for t, p, x in chemin]}

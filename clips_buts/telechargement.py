"""Télécharger un match depuis un lien (YouTube, etc.) avec yt-dlp, comme clips-studio
(sources/youtube.py).

- 1080p au plus : au-delà, le clip vertical n'y gagne rien (il fait 1080 de large) et
  l'analyse est plus lente.
- H.264 (avc1) en priorité : OpenCV le lit partout ; l'AV1 ne se lit pas toujours.
- Une vidéo déjà téléchargée n'est pas retéléchargée (même identifiant).
"""

import glob
import os
import subprocess

import imageio_ffmpeg

FORMAT = ("bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/"
          "bv*[height<=1080][vcodec^=avc1]+ba/"
          "bv*[height<=1080][vcodec!^=av01]+ba/"
          "b[height<=1080]/b")


VIDEO_SEULE = "bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080][vcodec!^=av01]/bv*[height<=1080]"
SON_SEUL = "ba[ext=m4a]/ba"


def est_un_lien(texte: str) -> bool:
    return texte.lower().startswith(("http://", "https://", "www."))


def telecharger(lien: str, dossier: str = "telechargements", journal=print) -> str:
    """Le chemin du fichier .mp4 téléchargé."""
    import yt_dlp

    os.makedirs(dossier, exist_ok=True)
    reglages = {
        "format": FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": os.path.join(dossier, "%(id)s.%(ext)s"),
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": False,
        # une connexion coupée en route reprend où elle s'était arrêtée (vu au 1er vrai test :
        # le son s'est arrêté à 4 Mo sur 10). Pas de http_chunk_size : avec, YouTube coupait à 4 Mo)
        "retries": 15,
        "fragment_retries": 15,
        "continuedl": True,
    }
    # YouTube exige maintenant un moteur JavaScript pour débloquer les vidéos : Deno,
    # installé dans l'env par pip (paquet « deno »), comme clips-studio le fait de son côté
    try:
        import deno
        reglages["js_runtimes"] = {"deno": {"path": deno.find_deno_bin()}}
    except ImportError:
        journal("Attention : Deno n'est pas installé (pip install deno), YouTube risque de refuser")
    with yt_dlp.YoutubeDL(reglages) as ydl:
        infos = ydl.extract_info(lien, download=False)
        deja = glob.glob(os.path.join(dossier, f"{infos['id']}.mp4"))
        if deja:
            journal(f"Déjà téléchargé : {deja[0]}")
            return deja[0]
        hauteur = infos.get("height") or "?"
        journal(f"Téléchargement : « {infos.get('title', lien)} » ({hauteur}p, "
                f"{(infos.get('duration') or 0) / 60:.0f} min)")
        try:
            ydl.process_info(infos)
        except yt_dlp.utils.DownloadError as e:
            journal(f"Téléchargement vidéo + son refusé ({str(e).strip()[:80]}...), "
                    "on les télécharge séparément")
            return _separement(lien, dossier, reglages, infos["id"], journal)
    fichier = os.path.join(dossier, f"{infos['id']}.mp4")
    if not os.path.exists(fichier):
        raise RuntimeError(f"Téléchargement introuvable : {fichier}")
    return fichier


def _separement(lien: str, dossier: str, reglages: dict, ident: str, journal) -> str:
    """Secours vu au 1er vrai test : demandés ensemble, YouTube coupait le son à 4 Mo
    (« 992 bytes read ») ; demandé seul, le même son passe. On télécharge donc la vidéo puis
    le son, chacun de son côté, et ffmpeg les assemble sans réencoder l'image."""
    import yt_dlp

    for f in glob.glob(os.path.join(dossier, f"{ident}*.part")):
        os.remove(f)          # un morceau commencé dans une autre session ne se reprend pas
    morceaux = {}
    for nom, fmt in (("video", VIDEO_SEULE), ("son", SON_SEUL)):
        r = dict(reglages, format=fmt, outtmpl=os.path.join(dossier, f"%(id)s.{nom}.%(ext)s"))
        r.pop("merge_output_format", None)
        with yt_dlp.YoutubeDL(r) as ydl:
            infos = ydl.extract_info(lien, download=True)
            morceaux[nom] = ydl.prepare_filename(infos)
    fichier = os.path.join(dossier, f"{ident}.mp4")
    son_aac = morceaux["son"].endswith((".m4a", ".mp4"))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-i", morceaux["video"], "-i", morceaux["son"], "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", *(["-c:a", "copy"] if son_aac else ["-c:a", "aac", "-b:a", "192k"]),
           "-movflags", "+faststart", fichier]
    subprocess.run(cmd, check=True)
    for f in morceaux.values():
        os.remove(f)
    return fichier

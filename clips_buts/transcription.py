"""Transcription de la parole avec faster-whisper (local, sur le processeur), avec l'instant de chaque mot.

Le résultat est gardé à côté de la vidéo (`<vidéo>.transcription.json`) : la 2e fois, c'est immédiat.
Limite : Whisper comprend mal la darija tunisienne (il l'écrit en arabe standard ou en français approximatif).
"""

import json
import os
import subprocess
from dataclasses import asdict, dataclass

from clips_buts.rendu import ffmpeg


@dataclass
class Mot:
    debut: float
    fin: float
    texte: str


@dataclass
class Phrase:
    debut: float
    fin: float
    texte: str
    mots: list[Mot]


def _fichier_cache(video: str, modele: str) -> str:
    return f"{os.path.splitext(video)[0]}.transcription-{modele}.json"


def transcrire(video: str, modele: str = "small", langue: str | None = None, journal=print) -> tuple[list[Phrase], str]:
    """(phrases, langue détectée)."""
    cache = _fichier_cache(video, modele)
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            d = json.load(f)
        journal(f"Transcription déjà faite : {cache}")
        return [Phrase(p["debut"], p["fin"], p["texte"], [Mot(**m) for m in p["mots"]]) for p in d["phrases"]], d["langue"]

    wav = os.path.splitext(video)[0] + ".16k.wav"
    subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", video,
                    "-vn", "-ac", "1", "-ar", "16000", wav], check=True)
    from faster_whisper import WhisperModel
    journal(f"Transcription (Whisper {modele}, sur le processeur)...")
    m = WhisperModel(modele, device="cpu", compute_type="int8")
    segments, info = m.transcribe(wav, language=langue, word_timestamps=True, vad_filter=True,
                                  beam_size=5, condition_on_previous_text=False)
    phrases = []
    for s in segments:
        mots = [Mot(round(w.start, 2), round(w.end, 2), w.word.strip()) for w in (s.words or []) if w.word.strip()]
        if mots:
            phrases.append(Phrase(round(s.start, 2), round(s.end, 2), s.text.strip(), mots))
            if len(phrases) % 20 == 0:
                journal(f"   ... {s.end / 60:.1f} min transcrites")
    os.remove(wav)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump({"langue": info.language, "phrases": [asdict(p) for p in phrases]}, f, ensure_ascii=False)
    journal(f"   {len(phrases)} phrases, langue : {info.language}")
    return phrases, info.language

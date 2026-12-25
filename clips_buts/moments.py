"""Choix des moments forts d'une interview / d'un stream par une IA locale (Ollama, qwen3:4b).

L'IA lit la transcription par morceaux de ~4 min. Chaque phrase y est numérotée : on lui demande des
numéros de phrases (début, fin) et pas des secondes, qu'un petit modèle invente facilement. Les bornes
tombent donc toujours sur des débuts / fins de phrases.
"""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from clips_buts.transcription import Phrase

OLLAMA = "http://127.0.0.1:11434/api/chat"
MODELE_IA = "qwen3:4b"
MORCEAU_S = 240.0        # durée de transcription lue par l'IA d'un coup
CHEVAUCHEMENT_S = 40.0   # pour ne pas couper un moment à cheval sur deux morceaux
DUREE_MIN, DUREE_MAX = 15.0, 60.0

CONSIGNE = """Tu es monteur vidéo pour TikTok et Instagram Reels, spécialisé football.
Voici la transcription d'une interview ou d'un stream. Chaque phrase est numérotée : [numéro] (minute:seconde) texte.

Trouve les {n} meilleurs moments à publier en clip vertical. Un bon moment :
- se comprend seul, sans le reste de la vidéo (il commence au début d'une idée) ;
- est drôle, surprenant, émouvant, polémique, une révélation ou une phrase forte ;
- finit sur la chute, la punchline ou la réaction ;
- dure entre {dmin:.0f} et {dmax:.0f} secondes.
Évite les passages neutres (présentations, remerciements, résumé de match sans émotion).

Pour chaque moment, donne : "debut" et "fin" = numéros de la première et de la dernière phrase,
"titre" = accroche courte (6 mots max) dans la langue de l'interview, "note" = potentiel viral de 1 à 10,
"pourquoi" = une phrase en français.

Transcription :
{texte}"""

SCHEMA = {
    "type": "object",
    "properties": {"moments": {"type": "array", "items": {
        "type": "object",
        "properties": {"debut": {"type": "integer"}, "fin": {"type": "integer"},
                       "titre": {"type": "string"}, "note": {"type": "integer"},
                       "pourquoi": {"type": "string"}},
        "required": ["debut", "fin", "titre", "note", "pourquoi"]}}},
    "required": ["moments"],
}


@dataclass
class Moment:
    debut: float
    fin: float
    titre: str
    note: int
    pourquoi: str
    phrases: list[Phrase]

    @property
    def duree(self) -> float:
        return self.fin - self.debut


def _mmss(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def demander_ia(consigne: str, modele: str = MODELE_IA, schema: dict = SCHEMA) -> dict:
    corps = {"model": modele, "stream": False, "think": False, "format": schema,
             "options": {"temperature": 0.3, "num_ctx": 8192},
             "messages": [{"role": "user", "content": consigne}]}
    derniere = None
    for essai in range(3):          # Ollama renvoie parfois une erreur 500 isolée : on réessaie
        req = urllib.request.Request(OLLAMA, json.dumps(corps).encode("utf-8"), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                reponse = json.loads(r.read())
            return json.loads(reponse["message"]["content"])
        except urllib.error.URLError as e:
            if isinstance(e.reason, ConnectionRefusedError):
                if essai == 0 and _demarrer_ollama():
                    continue
                raise RuntimeError("Ollama ne répond pas : lance l'application Ollama, puis recommence "
                                   f"(modèle utilisé : {modele}).") from e
            derniere = e
        except (OSError, json.JSONDecodeError, KeyError) as e:
            derniere = e
        corps["options"]["temperature"] = 0.5      # un tirage un peu différent
    raise ErreurIA(f"l'IA a échoué 3 fois ({derniere})")


def _demarrer_ollama() -> bool:
    """Lance `ollama serve` en arrière-plan s'il est installé, et attend qu'il réponde."""
    import os
    import shutil
    import subprocess
    import time
    exe = shutil.which("ollama") or os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
    if not os.path.exists(exe):
        return False
    print("   Ollama n'était pas lancé : démarrage...")
    subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(30):
        time.sleep(1)
        try:
            urllib.request.urlopen(OLLAMA.replace("/api/chat", "/api/tags"), timeout=2).close()
            return True
        except OSError:
            pass
    return False


class ErreurIA(Exception):
    pass


def _morceaux(phrases: list[Phrase]) -> list[tuple[int, int]]:
    """Indices [i, j) des phrases de chaque morceau lu par l'IA."""
    sortie, i = [], 0
    while i < len(phrases):
        j = i
        while j < len(phrases) and phrases[j].fin - phrases[i].debut <= MORCEAU_S:
            j += 1
        j = max(j, i + 1)
        sortie.append((i, j))
        if j >= len(phrases):
            break
        suivant = j
        while suivant > i + 1 and phrases[j - 1].fin - phrases[suivant - 1].debut < CHEVAUCHEMENT_S:
            suivant -= 1
        i = suivant
    return sortie


def _ajuster(phrases: list[Phrase], a: int, b: int) -> tuple[int, int] | None:
    """Ramène le moment entre DUREE_MIN et DUREE_MAX en ajoutant / retirant des phrases au bout."""
    a, b = max(0, min(a, b)), min(len(phrases) - 1, max(a, b))
    duree = lambda: phrases[b].fin - phrases[a].debut   # noqa: E731
    while duree() > DUREE_MAX and b > a:
        b -= 1                       # trop long : on garde le début (l'idée), on raccourcit la fin
    while duree() < DUREE_MIN:
        if b + 1 < len(phrases) and phrases[b + 1].debut - phrases[b].fin < 2.0:
            b += 1                   # la suite directe de la phrase
        elif a > 0 and phrases[a].debut - phrases[a - 1].fin < 2.0:
            a -= 1
        else:
            break
    if not (DUREE_MIN * 0.7 <= duree() <= DUREE_MAX):
        return None
    return a, b


CLASSEMENT = """Tu es monteur vidéo pour TikTok et Instagram Reels, spécialisé football.
Voici des extraits candidats d'une même interview / émission. Le public de la page veut rire, être surpris
ou ému : une blague, une moquerie entre joueurs ou consultants, une phrase culte, une révélation, un clash.
Une analyse tactique sans émotion ou une formule de politesse ne fait PAS un bon clip.
« [RIRES] » veut dire que les gens rient à la fin de l'extrait : c'est un très bon signe.

Choisis les {n} meilleurs extraits, du meilleur au moins bon. Pour chacun, écris un titre accrocheur EN
FRANÇAIS (5 à 9 mots) qui donne envie de regarder sans tout raconter (le nom du joueur aide).

Extraits :
{texte}"""

SCHEMA_CLASSEMENT = {
    "type": "object",
    "properties": {"classement": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "titre": {"type": "string"}},
        "required": ["id", "titre"]}}},
    "required": ["classement"],
}
TEXTE_MAX = 600          # lettres d'un extrait montrées pour le classement
RIRE_APRES = 4.0         # s : un rire jusqu'à ça après la fin fait partie du moment (on prolonge)


@dataclass
class _Candidat:
    a: int                    # première phrase
    b: int                    # dernière phrase
    origine: str              # "ia" ou "rires"
    note: int = 0
    titre: str = ""
    pourquoi: str = ""
    rire: float = 0.0         # force du rire à la fin
    fin_rire: float = 0.0     # fin prolongée pour garder le rire


def _rire_final(c: _Candidat, phrases: list[Phrase], pics: list[tuple[float, float]]) -> None:
    fin = phrases[c.b].fin
    proches = [(t, f) for t, f in pics if phrases[c.a].debut + 3 <= t <= fin + RIRE_APRES]
    proches = [(t, f) for t, f in proches if t >= fin - 6]           # le rire de la chute, pas un du milieu
    if proches:
        t, f = max(proches, key=lambda x: x[1])
        c.rire = f
        c.fin_rire = min(max(fin, t + 1.5), phrases[c.a].debut + DUREE_MAX)


def _depuis_rire(phrases: list[Phrase], t: float, force: float) -> _Candidat | None:
    """Un moment qui finit sur le rire à l'instant t : la chute juste avant, l'idée qui y mène avant."""
    avant = [k for k, p in enumerate(phrases) if p.debut <= t - 0.3]
    if not avant:
        return None
    b = avant[-1]
    meilleur, score_meilleur = None, -1.0
    for a in range(b, -1, -1):
        duree = phrases[b].fin - phrases[a].debut
        if duree > 40:
            break
        if duree < 12:
            continue
        score = 0.0
        if "?" in phrases[a].texte:
            score += 2                                    # une question pose la situation
        if a == 0 or phrases[a].debut - phrases[a - 1].fin >= 0.8:
            score += 1                                    # un silence avant : début d'une idée
        if a > 0 and phrases[a - 1].texte.rstrip().endswith((".", "!", "?")):
            score += 0.5
        score += duree / 100                              # à égalité, un peu plus de contexte
        if score > score_meilleur:
            meilleur, score_meilleur = a, score
    if meilleur is None:
        return None
    return _Candidat(meilleur, b, "rires", rire=force)


def _proposer_ia(phrases, nombre, modele, journal) -> list[_Candidat]:
    sortie = []
    morceaux = _morceaux(phrases)
    for k, (i, j) in enumerate(morceaux, 1):
        texte = "\n".join(f"[{n}] ({_mmss(phrases[n].debut)}) {phrases[n].texte}" for n in range(i, j))
        voulu = max(3, min(6, round(nombre * 2 * (j - i) / len(phrases)) + 1))
        journal(f"   IA : morceau {k}/{len(morceaux)} ({_mmss(phrases[i].debut)} - {_mmss(phrases[j - 1].fin)})...")
        try:
            r = demander_ia(CONSIGNE.format(n=voulu, dmin=DUREE_MIN, dmax=DUREE_MAX, texte=texte), modele)
        except ErreurIA as e:
            journal(f"   morceau ignoré : {e}")
            continue
        for m in r.get("moments", []):
            a, b = int(m.get("debut", -1)), int(m.get("fin", -1))
            if not (i <= a < j and i <= b < j + 3):      # numéros hors du morceau : inventés
                continue
            ajuste = _ajuster(phrases, a, b)
            if ajuste:
                sortie.append(_Candidat(*ajuste, "ia", int(m.get("note", 0)), str(m.get("titre", "")).strip(),
                                        str(m.get("pourquoi", "")).strip()))
    return sortie


def _fusionner(cands: list[_Candidat], phrases: list[Phrase]) -> list[_Candidat]:
    """Deux candidats qui se recouvrent beaucoup n'en font qu'un (le début de l'un, la fin de l'autre)."""
    cands = sorted(cands, key=lambda c: (c.a, c.b))
    sortie: list[_Candidat] = []
    for c in cands:
        fusionne = False
        for g in sortie:
            commun = min(phrases[c.b].fin, phrases[g.b].fin) - max(phrases[c.a].debut, phrases[g.a].debut)
            plus_court = min(phrases[c.b].fin - phrases[c.a].debut, phrases[g.b].fin - phrases[g.a].debut)
            if commun > 0.5 * plus_court:
                a, b = min(c.a, g.a), max(c.b, g.b)
                if phrases[b].fin - phrases[a].debut <= DUREE_MAX:
                    g.a, g.b = a, b
                elif c.rire > g.rire:
                    g.a, g.b = c.a, c.b                  # trop long ensemble : on garde celui qui a la chute
                g.rire = max(g.rire, c.rire)
                g.note = max(g.note, c.note)
                g.titre = g.titre or c.titre
                g.pourquoi = g.pourquoi or c.pourquoi
                g.origine = "ia+rires" if {g.origine, c.origine} == {"ia", "rires"} else g.origine
                fusionne = True
                break
        if not fusionne:
            sortie.append(c)
    return sortie


def _classer(cands: list[_Candidat], phrases, nombre, modele, journal) -> list[_Candidat]:
    texte = []
    for k, c in enumerate(cands):
        t = " ".join(p.texte for p in phrases[c.a:c.b + 1])
        if len(t) > TEXTE_MAX:
            t = t[:TEXTE_MAX // 3] + " [...] " + t[-2 * TEXTE_MAX // 3:]   # la fin compte : la chute
        texte.append(f"[{k}] ({_mmss(phrases[c.a].debut)}, {phrases[c.b].fin - phrases[c.a].debut:.0f} s)"
                     f"{' [RIRES]' if c.rire else ''} {t}")
    journal(f"   IA : comparaison de {len(cands)} extraits...")
    try:
        r = demander_ia(CLASSEMENT.format(n=min(nombre + 2, len(cands)), texte="\n\n".join(texte)),
                        modele, SCHEMA_CLASSEMENT)
    except ErreurIA as e:
        journal(f"   comparaison impossible ({e}) : classement par rires puis note")
        return sorted(cands, key=lambda c: (-c.rire, -c.note))
    ordre, vus = [], set()
    for x in r.get("classement", []):
        k = int(x.get("id", -1))
        if 0 <= k < len(cands) and k not in vus:
            vus.add(k)
            if str(x.get("titre", "")).strip():
                cands[k].titre = str(x["titre"]).strip()
            ordre.append(cands[k])
    # les oubliés de l'IA ensuite : d'abord ceux avec des rires
    reste = sorted((c for k, c in enumerate(cands) if k not in vus), key=lambda c: (-c.rire, -c.note))
    return ordre + reste


def choisir(phrases: list[Phrase], nombre: int = 5, modele: str = MODELE_IA, journal=print,
            rires: list[float] | None = None) -> list[Moment]:
    """1. l'IA propose des moments par morceaux ; 2. chaque rire du public propose le moment qui y mène ;
    3. l'IA compare tous les candidats ensemble et les classe (plus fiable qu'une note donnée seul)."""
    if not phrases:
        return []
    from clips_buts.sons import pics as pics_de
    pics = pics_de(rires) if rires else []
    cands = _proposer_ia(phrases, nombre, modele, journal)
    for t, f in pics:
        c = _depuis_rire(phrases, t, f)
        if c:
            cands.append(c)
    journal(f"   {len(cands)} candidats ({sum(c.origine == 'ia' for c in cands)} de l'IA, "
            f"{sum(c.origine == 'rires' for c in cands)} des rires)")
    cands = _fusionner(cands, phrases)
    for c in cands:
        _rire_final(c, phrases, pics)
    classes = _classer(cands, phrases, nombre, modele, journal) if len(cands) > 1 else cands

    gardes: list[Moment] = []
    for c in classes:
        deb = phrases[c.a].debut
        fin = max(phrases[c.b].fin, c.fin_rire)
        if any(deb < g.fin and g.debut < fin for g in gardes):
            continue
        pourquoi = c.pourquoi or "le public rit à la fin"
        if c.rire and c.pourquoi:
            pourquoi += " (rires à la fin)"
        gardes.append(Moment(deb, fin, c.titre, c.note, pourquoi, phrases[c.a:c.b + 1]))
        if len(gardes) >= nombre:
            break
    for rang, g in enumerate(gardes, 1):
        g.note = rang                       # désormais : le rang (1 = le meilleur)
    return sorted(gardes, key=lambda g: g.debut)

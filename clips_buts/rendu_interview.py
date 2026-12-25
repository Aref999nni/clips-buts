"""Clip vertical 1080x1920 d'un moment d'interview : cadre sur la personne qui parle, sous-titres mot par mot.

Cadrage, plan par plan (on ne glisse jamais à travers une coupe) :
- une seule personne bien visible -> le cadre la suit ;
- plusieurs personnes qui tiennent dans le cadre -> le cadre les prend ensemble ;
- plusieurs personnes trop écartées -> celle dont la tête bouge le plus (elle parle) si c'est net ;
  sinon, image entière au milieu sur un fond flou (rien n'est coupé, format courant sur TikTok).
"""

import subprocess
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from clips_buts import cadrage
from clips_buts.plans import decouper
from clips_buts.rendu import ENCODAGE, HAUTEUR, LARGEUR, _images, ffmpeg
from clips_buts.transcription import Mot

ECHANTILLONS_PAR_S = 5
PERSONNE_MIN = 0.30       # hauteur min (part de l'image) d'une personne qui compte
MEME_PERSONNE = 0.10      # écart de centre (part de la largeur) pour dire « c'est la même »
PRESENCE_MIN = 0.4        # part des échantillons du plan où une personne doit être vue
PAROLE_FENETRE = 1.5      # s : on compare le mouvement des têtes sur cette durée
PAROLE_NET = 1.6          # la tête qui bouge le plus doit bouger autant de fois plus que la 2e
PAROLE_PLAN = 1.6         # sur tout le plan, la tête la plus mobile doit l'être autant de fois plus
SEGMENT_MIN = 2.0        # s : durée min d'un choix de cadrage (sinon ça clignote)
LISSAGE = 1.0             # s : lissage du cadre (personnes qui bougent peu : cadre calme)

POLICES = ["C:/Windows/Fonts/seguibl.ttf", "C:/Windows/Fonts/arialbd.ttf"]
JAUNE = (255, 212, 0, 255)
BLANC = (255, 255, 255, 255)
NOIR = (0, 0, 0, 255)
TAILLE_SOUS_TITRE = 82
MOTS_PAR_GROUPE = 3
LETTRES_PAR_GROUPE = 18


@dataclass
class Vue:
    t: float
    plan: int
    personnes: list               # [(cx, cy, w, h)] des personnes qui comptent
    mouvements: list              # mouvement de la tête de chacune


@dataclass
class Choix:
    """Pour un échantillon : centre du cadre (fraction de largeur), ou None = image entière sur fond flou."""
    t: float
    plan: int
    x: float | None


# ---------- cadrage ----------

def _mouvement_tete(gris: np.ndarray, avant: np.ndarray, p) -> float:
    h, w = gris.shape
    cx, cy, pw, ph = p
    x0, x1 = int((cx - pw / 2) * w), int((cx + pw / 2) * w)
    y0 = int((cy - ph / 2) * h)
    y1 = y0 + int(min(ph * 0.3, pw * 0.8) * h)
    x0, x1, y0, y1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    return float(cv2.absdiff(gris[y0:y1, x0:x1], avant[y0:y1, x0:x1]).mean())


def observer(cap: cv2.VideoCapture, debut: float, fin: float, detecteur, plans) -> list[Vue]:
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    pas = max(1, round(fps / ECHANTILLONS_PAR_S))
    vues, avant = [], None
    for n, (t, frame) in enumerate(_images(cap, debut, fin)):
        gris = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
        if n % pas == 0 and avant is not None:
            i, _ = cadrage.plan_de(plans, t)
            _, personnes = detecteur(frame)
            gens = [p for p in personnes if p[3] >= PERSONNE_MIN]
            fond = float(np.median(cv2.absdiff(gris, avant)))
            vues.append(Vue(t, i, gens, [max(0.0, _mouvement_tete(gris, avant, p) - fond) for p in gens]))
        if n % pas == pas - 2 or pas == 1:
            avant = gris                 # l'image juste avant le prochain échantillon (mouvement sur 2 images)
    return vues


def _pistes(vues: list[Vue]) -> list[list[tuple[int, int]]]:
    """Regroupe les détections d'un plan par personne : [[(index vue, index personne)]]."""
    pistes: list[list[tuple[int, int]]] = []
    centres: list[float] = []
    for k, v in enumerate(vues):
        for j, p in enumerate(v.personnes):
            proches = [q for q in range(len(pistes)) if abs(centres[q] - p[0]) <= MEME_PERSONNE
                       and all(kk != k for kk, _ in pistes[q])]
            if proches:
                q = min(proches, key=lambda q: abs(centres[q] - p[0]))
                pistes[q].append((k, j))
                centres[q] = 0.7 * centres[q] + 0.3 * p[0]
            else:
                pistes.append([(k, j)])
                centres.append(p[0])
    return [p for p in pistes if len(p) >= PRESENCE_MIN * len(vues)]


def _choix_du_plan(vues: list[Vue], largeur: float) -> list[float | None]:
    pistes = _pistes(vues)
    if not pistes:
        return [None] * len(vues)              # personne : on montre tout
    def position(piste, k):                    # noqa: E306
        for kk, j in piste:
            if kk == k:
                return vues[k].personnes[j]
        return None

    xs_pistes = [[position(pi, k) for k in range(len(vues))] for pi in pistes]
    # remplir les trous d'une piste avec sa dernière position connue
    for xs in xs_pistes:
        connu = next((p for p in xs if p is not None), None)
        for k in range(len(xs)):
            if xs[k] is None:
                xs[k] = connu
            else:
                connu = xs[k]
    if len(pistes) == 1:
        return [xs_pistes[0][k][0] for k in range(len(vues))]
    gauche = min(p[0] - p[2] / 2 for xs in xs_pistes for p in xs)
    droite = max(p[0] + p[2] / 2 for xs in xs_pistes for p in xs)
    if droite - gauche <= largeur * 0.95:
        return [(gauche + droite) / 2] * len(vues)
    # qui parle ? mouvement des têtes, moyenné sur PAROLE_FENETRE
    mouv = np.zeros((len(pistes), len(vues)))
    for q, pi in enumerate(pistes):
        for k, j in pi:
            mouv[q, k] = vues[k].mouvements[j]
    # sur tout le plan : souvent une seule personne parle (l'interviewé), le journaliste écoute
    total = mouv.mean(axis=1)
    ordre_plan = np.argsort(-total)
    parleur_du_plan = ordre_plan[0] if total[ordre_plan[0]] >= PAROLE_PLAN * max(total[ordre_plan[1]], 0.05) else None
    demi = max(1, int(PAROLE_FENETRE * ECHANTILLONS_PAR_S / 2))
    sortie: list[float | None] = []
    for k in range(len(vues)):
        m = mouv[:, max(0, k - demi):k + demi + 1].mean(axis=1)
        ordre = np.argsort(-m)
        if m[ordre[0]] > 0.8 and m[ordre[0]] >= PAROLE_NET * max(m[ordre[1]], 0.1):
            sortie.append(xs_pistes[ordre[0]][k][0])
        elif parleur_du_plan is not None:
            sortie.append(xs_pistes[parleur_du_plan][k][0])
        else:
            sortie.append(None)
    return sortie


def _stabiliser(choix: list[float | None], largeur: float) -> list[float | None]:
    """Supprime les choix trop courts (moins de SEGMENT_MIN) : ils prennent la valeur d'à côté."""
    n_min = int(SEGMENT_MIN * ECHANTILLONS_PAR_S)
    cle = lambda x: None if x is None else round(x / (largeur / 2))     # noqa: E731  même cible ~
    segs: list[list] = []
    for x in choix:
        if segs and cle(segs[-1][0]) == cle(x):
            segs[-1][1] += 1
        else:
            segs.append([x, 1])
    for _ in range(3):
        for s in range(len(segs)):
            if segs[s][1] < n_min and len(segs) > 1:
                voisin = segs[s - 1] if s > 0 else segs[s + 1]
                segs[s][0] = voisin[0]
    sortie: list[float | None] = []
    k = 0
    for x, n in segs:
        for kk in range(k, k + n):
            sortie.append(None if x is None else (choix[kk] if choix[kk] is not None and cle(choix[kk]) == cle(x) else x))
        k += n
    return sortie


def cadrer(vues: list[Vue], largeur: float) -> list[Choix]:
    sortie: list[Choix] = []
    i = 0
    while i < len(vues):
        j = i
        while j < len(vues) and vues[j].plan == vues[i].plan:
            j += 1
        bloc = vues[i:j]
        xs = _stabiliser(_choix_du_plan(bloc, largeur), largeur)
        # lissage des morceaux « cadre » (pas à travers un passage en image entière)
        k = 0
        while k < len(xs):
            if xs[k] is None:
                k += 1
                continue
            m = k
            while m < len(xs) and xs[m] is not None:
                m += 1
            seg = np.array(xs[k:m], dtype=float)
            seg = cadrage._lisser(seg, LISSAGE * ECHANTILLONS_PAR_S)
            seg = cadrage._limiter_vitesse(seg, cadrage.VITESSE_MAX / ECHANTILLONS_PAR_S)
            xs[k:m] = list(np.clip(seg, largeur / 2, 1 - largeur / 2))
            k = m
        sortie += [Choix(v.t, v.plan, x) for v, x in zip(bloc, xs)]
        i = j
    return sortie


def _choix_a(choix: list[Choix], t: float, plan: int) -> float | None:
    pts = [c for c in choix if c.plan == plan] or choix
    avant = [c for c in pts if c.t <= t]
    apres = [c for c in pts if c.t > t]
    a = avant[-1] if avant else apres[0]
    b = apres[0] if apres else a
    if a.x is None or b.x is None:
        return a.x if (t - a.t) <= (b.t - t) else b.x
    if b.t == a.t:
        return a.x
    return a.x + (b.x - a.x) * (t - a.t) / (b.t - a.t)


# ---------- sous-titres ----------

@dataclass
class Groupe:
    debut: float
    fin: float
    mots: list[Mot] = field(default_factory=list)


def grouper(mots: list[Mot]) -> list[Groupe]:
    groupes: list[Groupe] = []
    for m in mots:
        g = groupes[-1] if groupes else None
        texte = " ".join(x.texte for x in g.mots) if g else ""
        if g is None or len(g.mots) >= MOTS_PAR_GROUPE or len(texte) + len(m.texte) > LETTRES_PAR_GROUPE \
                or m.debut - g.mots[-1].fin > 0.6 or g.mots[-1].texte.endswith((".", "?", "!")):
            groupes.append(Groupe(m.debut, m.fin, [m]))
        else:
            g.mots.append(m)
            g.fin = m.fin
    for a, b in zip(groupes, groupes[1:]):
        a.fin = min(b.debut, a.fin + 0.5)
    if groupes:
        groupes[-1].fin += 0.5
    return groupes


class Dessinateur:
    """Prépare les sous-titres en images transparentes (une par groupe et mot courant) et les colle."""

    def __init__(self, taille: int = TAILLE_SOUS_TITRE):
        chemin = next((p for p in POLICES if _existe(p)), None)
        self.police = ImageFont.truetype(chemin, taille) if chemin else ImageFont.load_default()
        self.police_titre = ImageFont.truetype(chemin, 64) if chemin else ImageFont.load_default()
        self.cache: dict = {}

    def _image_groupe(self, g: Groupe, courant: int) -> np.ndarray:
        cle = (id(g), courant)
        if cle in self.cache:
            return self.cache[cle]
        mots = [m.texte.upper() for m in g.mots]
        espace = self.police.getlength(" ")
        largeurs = [self.police.getlength(m) for m in mots]
        total = sum(largeurs) + espace * (len(mots) - 1)
        echelle = min(1.0, (LARGEUR - 100) / max(total, 1))
        police = self.police if echelle >= 1 else ImageFont.truetype(self.police.path, int(self.police.size * echelle))
        largeurs = [police.getlength(m) for m in mots]
        espace = police.getlength(" ")
        total = sum(largeurs) + espace * (len(mots) - 1)
        h = police.size + 40
        im = Image.new("RGBA", (LARGEUR, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        x = (LARGEUR - total) / 2
        for k, (m, lw) in enumerate(zip(mots, largeurs)):
            d.text((x, 20), m, font=police, fill=JAUNE if k == courant else BLANC,
                   stroke_width=max(4, police.size // 11), stroke_fill=NOIR)
            x += lw + espace
        a = np.array(im)
        self.cache[cle] = a
        return a

    def image_titre(self, titre: str) -> np.ndarray:
        cle = ("titre", titre)
        if cle not in self.cache:
            police = self.police_titre
            lignes, ligne = [], ""
            for mot in titre.split():
                essai = (ligne + " " + mot).strip()
                if police.getlength(essai) > LARGEUR - 200 and ligne:
                    lignes.append(ligne)
                    ligne = mot
                else:
                    ligne = essai
            lignes.append(ligne)
            hl = police.size + 16
            im = Image.new("RGBA", (LARGEUR, hl * len(lignes) + 50), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            lmax = max(police.getlength(l) for l in lignes)
            x0 = (LARGEUR - lmax) / 2 - 30
            d.rounded_rectangle((x0, 5, LARGEUR - x0, hl * len(lignes) + 40), radius=24, fill=BLANC)
            for k, l in enumerate(lignes):
                d.text(((LARGEUR - police.getlength(l)) / 2, 18 + k * hl), l, font=police, fill=NOIR)
            self.cache[cle] = np.array(im)
        return self.cache[cle]

    def coller(self, image: np.ndarray, rgba: np.ndarray, y_centre: int) -> None:
        h = rgba.shape[0]
        y0 = max(0, min(HAUTEUR - h, y_centre - h // 2))
        zone = image[y0:y0 + h]
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255
        zone[:] = (zone * (1 - alpha) + rgba[:, :, 2::-1] * alpha).astype(np.uint8)

    def sous_titre(self, image: np.ndarray, groupes: list[Groupe], t: float, y_centre: int) -> None:
        for g in groupes:
            if g.debut <= t < g.fin:
                courant = max((k for k, m in enumerate(g.mots) if m.debut <= t), default=0)
                self.coller(image, self._image_groupe(g, courant), y_centre)
                return


def _existe(p: str) -> bool:
    import os
    return os.path.exists(p)


# ---------- fabrication ----------

def _image_entiere(frame: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Image entière au milieu, sur un fond flou fait de la même image. Rend (image, haut, bas) de la vidéo."""
    H, W = frame.shape[:2]
    l = int(H * 9 / 16)
    x0 = (W - l) // 2
    fond = cv2.resize(frame[:, x0:x0 + l], (LARGEUR // 8, HAUTEUR // 8), interpolation=cv2.INTER_AREA)
    fond = cv2.GaussianBlur(fond, (0, 0), 6)
    fond = cv2.resize(fond, (LARGEUR, HAUTEUR), interpolation=cv2.INTER_LINEAR)
    fond = (fond * 0.55).astype(np.uint8)
    h = int(round(H * LARGEUR / W))
    devant = cv2.resize(frame, (LARGEUR, h), interpolation=cv2.INTER_CUBIC)
    haut = (HAUTEUR - h) // 2 - 80
    fond[haut:haut + h] = devant
    return fond, haut, haut + h


def rendre_moment(source: str, debut: float, fin: float, mots: list[Mot], titre: str, sortie: str,
                  detecteur, sous_titres: bool = True) -> dict:
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    l_coupe = min(W, int(round(H * 9 / 16)))
    largeur = l_coupe / W

    plans = decouper(cap, debut, fin)
    vues = observer(cap, debut, fin, detecteur, plans)
    choix = cadrer(vues, largeur) if vues else []

    dessin = Dessinateur()
    groupes = grouper([m for m in mots if debut <= m.debut < fin]) if sous_titres else []
    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{LARGEUR}x{HAUTEUR}", "-r", f"{fps}", "-i", "-",
           "-ss", f"{debut:.3f}", "-t", f"{fin - debut:.3f}", "-i", source,
           "-map", "0:v", "-map", "1:a:0", *ENCODAGE, "-shortest", sortie]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    entiere = 0
    try:
        for n, (t, frame) in enumerate(_images(cap, debut, fin)):
            i, _ = cadrage.plan_de(plans, t)
            x = _choix_a(choix, t, i) if choix else None
            if x is None:
                entiere += 1
                image, haut, bas = _image_entiere(frame)
                y_sous_titre, y_titre = bas + 170, max(140, haut - 140)
                montrer_titre = True
            else:
                x0 = int(round(min(max(x * W - l_coupe / 2, 0), W - l_coupe)))
                image = cv2.resize(frame[:, x0:x0 + l_coupe], (LARGEUR, HAUTEUR), interpolation=cv2.INTER_CUBIC)
                y_sous_titre, y_titre = int(HAUTEUR * 0.72), 230
                montrer_titre = t - debut < 4.0       # le titre ne cache pas le visage longtemps
            if titre and montrer_titre:
                dessin.coller(image, dessin.image_titre(titre), y_titre)
            if groupes:
                dessin.sous_titre(image, groupes, t, y_sous_titre)
            proc.stdin.write(image.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg a échoué ({proc.returncode})")
    total = max(1, round((fin - debut) * fps))
    return {"plans": len(plans), "image_entiere": round(entiere / total, 2),
            "cadrage": [(round(c.t, 2), c.plan, None if c.x is None else round(c.x, 3)) for c in choix]}

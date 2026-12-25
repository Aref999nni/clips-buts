"""Cadrage 9:16 : où placer la fenêtre verticale dans l'image 16:9, image par image.

Ce qui change par rapport à clips-studio (sports/soccer/ball.py) :
- clips-studio cadre « en direct » : médiane des dernières positions + un contrôleur qui
  limite la vitesse, donc le cadre arrive toujours en retard sur l'action (le but collé au
  bord dans la vidéo exemple). Ici le clip est déjà fini quand on le cadre : on lisse avec
  les positions d'avant ET d'après, et on décale le cadre de AVANCE secondes en avance.
- sans ballon, clips-studio vise la médiane de tous les joueurs (arbitre compris), qui tire
  vers le milieu du terrain. Ici on vise le groupe de joueurs le plus serré, là où est l'action
  (dans une mêlée devant le but, c'est le but).
"""

from dataclasses import dataclass

import numpy as np

from clips_buts.plans import Plan

PERSONNE, BALLON = 0, 32
ECHANTILLONS_PAR_S = 5.0
CONF_BALLON = 0.15          # le ballon est petit et flou : on prend les détections faibles...
CONF_BALLON_NOUVEAU = 0.30  # ...mais un ballon qu'on ne suivait pas doit être plus sûr
CONF_PERSONNE = 0.30
SAUT_MAX = 0.15             # part de la largeur que le ballon peut parcourir en 1/5 s
TROU_MAX = 3.0              # s : ballon perdu moins longtemps que ça = on relie avant et après
MEMOIRE_BALLON = 1.0        # s pendant lesquelles une position de ballon reste valable
GROS_PLAN = 0.35            # une personne aussi haute (part de l'image) fait un gros plan
HAUT_TRIBUNES = 0.12        # un « ballon » plus haut que ça est dans les tribunes ou une pub
LISSAGE_JEU = 0.5           # s (écart-type du lissage) en plan de jeu
LISSAGE_CALME = 1.0         # s en gros plan / public : cadre plus calme
AVANCE = 0.3                # s : le cadre vise où sera l'action, pas où elle était
VITESSE_MAX = 0.6           # part de la largeur de l'image par seconde


@dataclass
class Echantillon:
    t: float                    # secondes dans la vidéo source
    plan: int                   # index du plan (changement de plan = pas de glissement)
    type: str
    ballons: list               # [(x, y, conf)] en fractions de l'image
    personnes: list             # [(x, y, w, h)]


class Detecteur:
    def __init__(self, modele: str = "yolo11n.pt", taille: int = 1280):
        from ultralytics import YOLO
        self.modele = YOLO(modele)
        self.taille = taille

    def __call__(self, frame) -> tuple[list, list]:
        h, w = frame.shape[:2]
        r = self.modele.predict(frame, classes=[PERSONNE, BALLON], conf=CONF_BALLON,
                                imgsz=self.taille, verbose=False)[0]
        ballons, personnes = [], []
        for (x0, y0, x1, y1), cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(),
                                               r.boxes.conf.tolist()):
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            if int(cls) == BALLON:
                if cy > HAUT_TRIBUNES:
                    ballons.append((cx, cy, conf))
            elif conf >= CONF_PERSONNE:
                personnes.append((cx, cy, (x1 - x0) / w, (y1 - y0) / h))
        return ballons, personnes


def plan_de(plans: list[Plan], t: float) -> tuple[int, Plan | None]:
    for i, p in enumerate(plans):
        if p.debut <= t < p.fin:
            return i, p
    return -1, None


def _groupe_serre(personnes: list, largeur: float, proche_de: float | None) -> float | None:
    """Le centre de la fenêtre (de la largeur du cadre) qui contient le plus de joueurs."""
    xs = sorted(p[0] for p in personnes if p[3] > 0.02)
    if not xs:
        return None
    meilleur, score_meilleur = None, -1.0
    for x in xs:
        dedans = [v for v in xs if abs(v - x) <= largeur / 2]
        score = len(dedans)
        if proche_de is not None:
            score -= abs(x - proche_de) * 2      # à égalité, rester près de l'action d'avant
        if score > score_meilleur:
            meilleur, score_meilleur = float(np.mean(dedans)), score
    return meilleur


def cibles(echantillons: list[Echantillon], largeur: float) -> list[float | None]:
    """Où viser pour chaque échantillon (centre x en fraction de largeur), None si rien vu.

    1. le ballon suivi image par image (saut limité) ;
    2. trous de moins de TROU_MAX entre deux positions sûres du même plan : on relie les deux
       (on connaît toute la vidéo à l'avance ; avant, le cadre partait sur les joueurs) ;
    3. sinon : dernière position pendant MEMOIRE_BALLON, puis le groupe de joueurs le plus serré.
    """
    n = len(echantillons)
    vu: list[float | None] = [None] * n
    gros: list[float | None] = [None] * n
    ballon = None                       # (x, t) dernière position sûre
    plan_courant = None
    for k, e in enumerate(echantillons):
        if e.plan != plan_courant:
            ballon, plan_courant = None, e.plan
        if e.type in ("gros_plan", "public"):
            grands = [p for p in e.personnes if p[3] >= GROS_PLAN]
            if grands:
                gros[k] = max(grands, key=lambda p: p[2] * p[3])[0]
            continue
        trouve = None
        cands = sorted(e.ballons, key=lambda b: -b[2])
        if ballon is not None and e.t - ballon[1] <= TROU_MAX:
            pas = max(1.0, (e.t - ballon[1]) * ECHANTILLONS_PAR_S)
            proches = [b for b in cands if abs(b[0] - ballon[0]) <= SAUT_MAX * pas]
            if proches:
                trouve = min(proches, key=lambda b: abs(b[0] - ballon[0]))
        if trouve is None and cands and cands[0][2] >= CONF_BALLON_NOUVEAU:
            trouve = cands[0]
        if trouve is not None:
            ballon = (trouve[0], e.t)
            vu[k] = trouve[0]

    sortie: list[float | None] = []
    dernier_vu = None
    for k, e in enumerate(echantillons):
        if e.type in ("gros_plan", "public"):
            sortie.append(gros[k])
            continue
        if vu[k] is not None:
            dernier_vu = vu[k]
            sortie.append(vu[k])
            continue
        a = next((i for i in range(k - 1, -1, -1) if echantillons[i].plan == e.plan and vu[i] is not None
                  and e.t - echantillons[i].t <= TROU_MAX), None)
        b = next((i for i in range(k + 1, n) if echantillons[i].plan == e.plan and vu[i] is not None
                  and echantillons[i].t - e.t <= TROU_MAX), None)
        if a is not None and b is not None and echantillons[b].t - echantillons[a].t <= TROU_MAX:
            f = (e.t - echantillons[a].t) / (echantillons[b].t - echantillons[a].t)
            sortie.append(vu[a] + (vu[b] - vu[a]) * f)          # entre deux positions connues
        elif a is not None and e.t - echantillons[a].t <= MEMOIRE_BALLON:
            sortie.append(vu[a])
        elif b is not None and echantillons[b].t - e.t <= MEMOIRE_BALLON:
            sortie.append(vu[b])                                  # le ballon arrive : on l'attend
        else:
            dernier = dernier_vu if dernier_vu is not None else None
            sortie.append(_groupe_serre(e.personnes, largeur * 0.8, dernier))
    return sortie


def _lisser(xs: np.ndarray, sigma_ech: float) -> np.ndarray:
    if sigma_ech <= 0 or len(xs) < 3:
        return xs
    r = int(3 * sigma_ech) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_ech) ** 2)
    k /= k.sum()
    bord = np.pad(xs, r, mode="edge")
    return np.convolve(bord, k, mode="valid")


def _limiter_vitesse(xs: np.ndarray, pas_max: float) -> np.ndarray:
    """Dans les deux sens, pour ne pas prendre de retard sur un démarrage brusque."""
    a = xs.copy()
    for i in range(1, len(a)):
        a[i] = np.clip(a[i], a[i - 1] - pas_max, a[i - 1] + pas_max)
    b = xs.copy()
    for i in range(len(b) - 2, -1, -1):
        b[i] = np.clip(b[i], b[i + 1] - pas_max, b[i + 1] + pas_max)
    return (a + b) / 2


def chemin(echantillons: list[Echantillon], largeur: float) -> list[tuple[float, int, float]]:
    """[(t, plan, centre x)] : le centre du cadre, lissé plan par plan, jamais à travers une coupe."""
    lo, hi = largeur / 2, 1 - largeur / 2
    vises = cibles(echantillons, largeur)
    sortie = []
    i = 0
    while i < len(echantillons):
        j = i
        while j < len(echantillons) and echantillons[j].plan == echantillons[i].plan:
            j += 1
        bloc = echantillons[i:j]
        xs = np.array([np.nan if v is None else v for v in vises[i:j]], dtype=float)
        connus = ~np.isnan(xs)
        if connus.any():
            idx = np.arange(len(xs))
            xs = np.interp(idx, idx[connus], xs[connus])
        else:
            xs = np.full(len(xs), 0.5)
        calme = bloc[0].type in ("gros_plan", "public")
        xs = _lisser(xs, (LISSAGE_CALME if calme else LISSAGE_JEU) * ECHANTILLONS_PAR_S)
        if not calme and len(xs) > 1:
            decale = int(round(AVANCE * ECHANTILLONS_PAR_S))
            xs = np.concatenate([xs[decale:], np.repeat(xs[-1], decale)]) if decale < len(xs) else xs
        xs = _limiter_vitesse(xs, VITESSE_MAX / ECHANTILLONS_PAR_S)
        xs = np.clip(xs, lo, hi)
        sortie += [(e.t, e.plan, float(x)) for e, x in zip(bloc, xs)]
        i = j
    return sortie


def centre_a(chemin_: list[tuple[float, int, float]], t: float, plan: int) -> float:
    """Centre du cadre à l'instant t (interpolé entre les échantillons du même plan)."""
    pts = [(ti, x) for ti, p, x in chemin_ if p == plan]
    if not pts:
        pts = [(ti, x) for ti, _, x in chemin_]
    ts, xs = zip(*pts)
    return float(np.interp(t, ts, xs))

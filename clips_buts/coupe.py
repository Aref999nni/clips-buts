"""Où couper le clip d'un but : début, fin et ralenti, calés sur les changements de plan.

clips-studio coupe toujours 14 s avant et 10 s après le but (sports/core/windows.py), même
au milieu d'un plan sans rapport. Ici :
- début : vers 12 s avant le but, mais jamais sur un gros plan ou une transition qui n'a
  rien à voir (on avance au plan de jeu suivant), et au début du plan de jeu quand il
  commence assez près ;
- fin : sur un changement de plan entre 6 et 20 s après le but (célébration complète) ;
- ralenti : un plan, dans la minute qui suit, qui remontre les images du but (même caméra,
  donc presque les mêmes images) est ajouté à la fin.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from clips_buts.plans import Plan, decouper, mesurer

AVANT_CIBLE = 12.0
AVANT_MAX = 18.0
AVANT_MIN = 4.0
APRES_MIN = 6.0
APRES_CIBLE = 10.0
APRES_MAX = 20.0
REPRISE_APRES = 2.5     # s après le but : un plan de jeu qui commence après...
REPRISE_DUREE = 2.5     # ...et dure au moins ça veut dire que le jeu a repris
MARGE_FONDU = 0.2       # s : on commence un peu après un changement de plan (fin du fondu)
BOUT_MIN = 1.5         # s : on ne commence pas dans le dernier petit bout d'un plan
RALENTI_APRES = 60.0    # s après le but où chercher le ralenti
RALENTI_RESSEMBLANCE = 0.80
RALENTI_VOISIN = 0.60
RALENTI_MAX = 12.0
DUREE_MAX = 45.0


@dataclass
class Morceau:
    debut: float
    fin: float
    nom: str            # "action" ou "ralenti"


@dataclass
class Coupe:
    but: float
    morceaux: list[Morceau]
    plans: list[Plan]
    raisons: list[str] = field(default_factory=list)

    @property
    def duree(self) -> float:
        return sum(m.fin - m.debut for m in self.morceaux)


def _plan_a(plans: list[Plan], t: float) -> Plan | None:
    for p in plans:
        if p.debut <= t < p.fin:
            return p
    return plans[-1] if plans and t >= plans[-1].fin else None


def choisir_debut(plans: list[Plan], but: float, raisons: list[str]) -> float:
    cible = but - AVANT_CIBLE
    p = _plan_a(plans, cible)
    if p is None:
        return max(0.0, cible)
    # sur un gros plan, du public ou une transition : on avance jusqu'au jeu
    i = plans.index(p)
    while p.type != "jeu" or p.fin - max(cible, p.debut) < BOUT_MIN:
        if i + 1 >= len(plans) or plans[i + 1].debut > but - AVANT_MIN:
            break
        raisons.append(f"début : on saute le plan {p.type} {p.debut:.1f}-{p.fin:.1f}")
        i += 1
        p = plans[i]
        cible = p.debut
    if p.debut >= but - AVANT_MAX:
        raisons.append(f"début : au début du plan de jeu ({p.debut:.1f})")
        return p.debut + MARGE_FONDU
    raisons.append(f"début : au milieu d'un long plan de jeu ({cible:.1f})")
    return cible


def choisir_fin(plans: list[Plan], but: float, raisons: list[str]) -> float:
    cible = but + APRES_CIBLE
    # un nouveau plan de jeu un peu long après le but = le jeu a repris (ou l'action suivante
    # d'une compilation) : le clip s'arrête avant. Le ralenti, lui, est cherché à part.
    for p in plans:
        if p.debut > but + REPRISE_APRES and p.type == "jeu" and p.duree >= REPRISE_DUREE:
            if p.debut <= but + APRES_MAX:
                raisons.append(f"fin : le jeu reprend à {p.debut:.1f}, on s'arrête avant")
                return p.debut
            break
    coupures = [p.debut for p in plans if but + APRES_MIN <= p.debut <= but + APRES_MAX]
    if coupures:
        fin = min(coupures, key=lambda c: abs(c - cible))
        raisons.append(f"fin : sur le changement de plan à {fin:.1f}")
        return fin
    raisons.append(f"fin : pas de changement de plan entre +{APRES_MIN:.0f} et +{APRES_MAX:.0f} s, fin à +{APRES_CIBLE:.0f} s")
    return cible


def _normaliser(g: np.ndarray) -> np.ndarray:
    g = g - g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def _en_direct(cap: cv2.VideoCapture, p: Plan, score) -> bool:
    """Le score TV est affiché sur ce plan : c'est du direct, pas un ralenti (la télé cache le
    score pendant ses ralentis). Vu sur Barça-Real : une autre action filmée par la même caméra
    au même endroit, 55 s après le but, ressemblait au but à 0,88."""
    if score is None:
        return False
    from clips_buts.incrustation import affiche
    vus = 0
    instants = np.linspace(p.debut + 0.1, p.fin - 0.1, 5)
    for t in instants:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, frame = cap.read()
        vus += bool(ok and affiche(score, frame))
    return vus >= len(instants) / 2


def chercher_ralenti(cap: cv2.VideoCapture, plans: list[Plan], but: float, fin: float,
                     raisons: list[str], score=None) -> Morceau | None:
    """Un plan après la fin du clip qui remontre les images des 3 dernières secondes avant le but,
    sans le score TV à l'écran (sinon c'est du direct)."""
    reference = [_normaliser(im.gris) for im in mesurer(cap, but - 3.0, but + 0.5)[::2]]
    if not reference:
        return None
    ref = np.stack([r.ravel() for r in reference])

    def ressemblance(p: Plan) -> float:
        images = mesurer(cap, p.debut, min(p.fin, p.debut + RALENTI_MAX))[::3]
        if not images:
            return 0.0
        cand = np.stack([_normaliser(im.gris).ravel() for im in images])
        return float((cand @ ref.T).max())

    apres = [p for p in plans if p.debut >= fin - 0.5 and p.debut <= but + RALENTI_APRES]
    for k, p in enumerate(apres):
        if p.type == "transition":
            continue
        r = ressemblance(p)
        if r < RALENTI_RESSEMBLANCE:
            continue
        if _en_direct(cap, p, score):
            raisons.append(f"ralenti : {p.debut:.1f}-{p.fin:.1f} ressemble au but ({r:.2f}) mais le score "
                           "TV est affiché : c'est du direct, écarté")
            continue
        # un ralenti peut être coupé en plusieurs plans (angle, image dupliquée du ralenti) :
        # on prend aussi les plans voisins qui ressemblent encore au but
        a, b = k, k
        while a > 0 and apres[a - 1].type in ("jeu", "gros_plan") and ressemblance(apres[a - 1]) >= RALENTI_VOISIN \
                and not _en_direct(cap, apres[a - 1], score):
            a -= 1
        while b + 1 < len(apres) and apres[b + 1].type in ("jeu", "gros_plan") \
                and apres[b + 1].fin - apres[a].debut <= RALENTI_MAX and ressemblance(apres[b + 1]) >= RALENTI_VOISIN \
                and not _en_direct(cap, apres[b + 1], score):
            b += 1
        debut, fin_r = apres[a].debut, min(apres[b].fin, apres[a].debut + RALENTI_MAX)
        raisons.append(f"ralenti : {debut:.1f}-{fin_r:.1f} (ressemblance {r:.2f})")
        return Morceau(debut + MARGE_FONDU, fin_r, "ralenti")
    raisons.append("ralenti : aucun plan ne remontre le but")
    return None


def couper(cap: cv2.VideoCapture, but: float, duree_video: float, ralenti: bool = True,
           detecteur=None, score=None) -> Coupe:
    """La coupe du clip d'un but à `but` secondes (le moment où le ballon entre)."""
    plans = decouper(cap, max(0.0, but - AVANT_MAX - 5), min(duree_video, but + RALENTI_APRES + 5), detecteur)
    raisons: list[str] = []
    debut = choisir_debut(plans, but, raisons)
    fin = min(duree_video, choisir_fin(plans, but, raisons))
    morceaux = [Morceau(debut, fin, "action")]
    if ralenti:
        r = chercher_ralenti(cap, plans, but, fin, raisons, score)
        if r is not None:
            if r.debut - fin < 1.0:
                morceaux[0].fin = r.fin      # le ralenti suit directement : on prolonge
            else:
                morceaux.append(r)
    # trop long : on raccourcit la préparation, jamais le but
    trop = sum(m.fin - m.debut for m in morceaux) - DUREE_MAX
    if trop > 0:
        morceaux[0].debut = min(morceaux[0].debut + trop, but - AVANT_MIN)
        raisons.append(f"trop long : début avancé de {trop:.1f} s")
    return Coupe(but, morceaux, plans, raisons)

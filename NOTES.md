# Clips-buts — notes de départ (16/12/2026)

But : donner un long match (lien YouTube ou fichier) et obtenir les buts en clips 9:16
prêts pour TikTok / Instagram. Plus tard : moments forts d'interviews et de streams.

## Environnement
- Env conda **`clips-buts`** (Python 3.11) : `C:\Users\Bonjour\anaconda3\envs\clips-buts\python.exe`
- `vendor/clips-studio/` : copie de https://github.com/ColinGPT9/clips-studio (commit e9a1f28, licence Apache-2.0,
  garder LICENSE et NOTICE si on réutilise du code).

## Comment clips-studio fait les clips de buts
- `sports/soccer/scoreboard.py` : lit le score à l'écran (RapidOCR). Un but = changement de score confirmé
  par la lecture suivante, daté par le cri du public le plus fort juste avant (`sports/core/detect.py`).
- `sports/core/windows.py` : le clip = **14 s avant et 10 s après le but, durée fixe**
  (`config/sports.yaml`, `events.goal`).
- `sports/soccer/ball.py` : recadrage 9:16 qui suit le ballon (YOLOv8n à 1280 px, 5 images/s), sinon la médiane
  des joueurs, sinon le joueur en gros plan. Mouvement lissé (médiane sur 3 + HoldMove, vitesse max 0,8).

## Bugs de la vidéo exemple et leur cause probable
| Bug | Cause dans le code |
|---|---|
| Début sur un gros plan sans rapport (0-1,6 s) | `windows.py` coupe à « but − 14 s » sans se caler sur un changement de plan |
| Fin brutale, pas de ralenti | « but + 10 s » fixe ; les ralentis sont regroupés avec le but puis écartés (un clip par but) |
| But collé au bord gauche (6-8 s) | dans la mêlée le ballon est perdu ; repli sur la médiane de **tous** les joueurs (arbitre compris), qui tire vers le milieu ; le lissage ajoute du retard |
| Score à l'écran coupé | le cadre ne suit que l'action, rien ne protège la zone du score |
| Son en 96 kHz | réglage d'export à forcer à 48 kHz |

## Étape « coupe » (faite le 16/12/2026)
```powershell
C:\Users\Bonjour\anaconda3\envs\clips-buts\python.exe clips_buts.py --video match.mp4 --buts 1:32,4:51 --sortie clips
```
- `clips_buts/plans.py` : changements de plan (coupures franches + fondus courts) et type de plan
  (jeu / gros_plan / public / transition, d'après la part de pelouse, au centre aussi).
- `clips_buts/coupe.py` : début ~12 s avant le but, avancé au plan de jeu si on tombe sur un gros plan ;
  fin sur un changement de plan entre +6 et +20 s, ou avant la reprise du jeu ; ralenti ajouté si un plan
  dans la minute qui suit remontre les images du but (ressemblance >= 0,80).
- `clips_buts/rendu.py` : ffmpeg, H.264 + AAC 48 kHz. Le clip reste en 16:9 (le 9:16 = étape cadrage).
- Test sur `78653.mp4` (compilation Real–Osasuna, buts à 1:32, 4:51, 7:15, 7:55.5 (en fait un arrêt du gardien, voir plus bas), 8:56) : les 5 clips
  commencent sur le jeu, montrent le but et finissent sur la célébration (dossier `test_osasuna/`).
- Ralenti : testé seulement sur une vidéo fabriquée (but remis au ralenti) ; la compilation n'en a pas.
  À vérifier sur un vrai match TV.
- Les moments des buts sont donnés à la main ; la détection automatique viendra de clips-studio
  (score à l'écran + cri du public).

## Étape « cadrage 9:16 » (faite le 16/12/2026)
- Sortie par défaut : 1080x1920, H.264 high, bt709, AAC 48 kHz (`--format horizontal` garde le 16:9).
- `clips_buts/cadrage.py` : yolo11n à 1280 px, 5 fois par seconde. Vise le ballon (suivi, sauts
  impossibles rejetés, pas de « ballon » dans les tribunes), sinon le groupe de joueurs le plus serré
  (pas la médiane de tous). Lissage avec le passé ET le futur (le clip est fini quand on le cadre),
  cadre en avance de 0,3 s, vitesse limitée dans les deux sens, jamais de glissement à travers une coupe.
- `clips_buts/incrustation.py` : trouve le score TV (partie fixe à contours nets du haut de l'image,
  sur 40 images autour du but) et le recolle en haut au centre, sous la barre TikTok. Le score d'origine
  est flouté s'il passe dans le cadre. Gardé affiché pendant les ralentis TV (dernier vu).
- Test sur les 5 buts de `78653.mp4` (`test_vertical/`) : le but est dans le cadre à chaque fois, score
  trouvé et lisible pour les 5. Ballon vu sur 45-73 % des échantillons (vidéo 640x360).
- Vitesse CPU : ~70 s par clip de 20 s (dont ~0,35 s par détection YOLO et le redimensionnement).
- Limites : vidéo source 640x360 donc image floue une fois agrandie (prendre le 1080p sur YouTube) ;
  pas de détection des buts eux-mêmes (cages) ; l'arbitre compte comme un joueur.

## Étape « détection automatique des buts » (faite le 17/12/2026)
```powershell
C:\Users\Bonjour\anaconda3\envs\clips-buts\python.exe clips_buts.py --video match.mp4 --sortie clips
```
(`--buts` n'est plus obligatoire : sans lui, détection automatique.)
- `clips_buts/score_tv.py` : RapidOCR lit le score TV une fois, retient la place des 2 chiffres, puis
  compare ces 2 petits morceaux chaque seconde et ne relit le texte que s'ils changent (7 lectures pour
  9 min). Nouveau score accepté s'il est lu 2 fois de suite et qu'il augmente.
- `clips_buts/buts.py` : le score change 3 à 15 s après le but (plus avec la VAR). Le but = le dernier
  passage « plan de jeu -> gros plan / public » avant le changement, après le changement précédent,
  ralentis écartés ; un plus ancien n'est pris que s'il est nettement plus bruyant (pic de son).
- `plans.py` : un plan « jeu » où quelqu'un fait plus de 70 % de la hauteur devient « gros_plan »
  (arbitre ou joueur filmé de près sur fond de pelouse). Action filmée de près : 45-54 %.
- **Vérité terrain corrigée** (lue sur l'horloge TV) : buts à 92 s, 291 s, 435 s, **486,8 s** (76e min ;
  7:55 = 69e min = arrêt du gardien, pas un but), 536 s (but à la 86e, VAR, score mis à jour à 88:05).
- Résultat automatique : 91,7 / 291,2 / 435,1 / 486,3 / 535,9 s -> 5/5 à moins de 0,6 s. Clips dans `test_auto/`.
- Limites : testé sur une seule vidéo (une compilation, son retravaillé) ; il faut un score TV à
  l'écran (sinon `--buts`) ; un but annulé dont le score n'a pas bougé n'est pas pris (voulu).

## Étape « lien YouTube » (faite le 17/12/2026)
```powershell
C:\Users\Bonjour\anaconda3\envs\clips-buts\python.exe clips_buts.py --video "https://www.youtube.com/watch?v=..." --sortie clips
```
- `clips_buts/telechargement.py` : yt-dlp, 1080p max, H.264 en priorité (OpenCV le lit partout), mp4.
  Gardé dans `telechargements/` (pas retéléchargé la fois suivante).
- YouTube exige un moteur JavaScript : **Deno**, installé par pip dans l'env (`pip install deno`).
  Sans lui : « Requested format is not available ».
- Test : film libre Big Buck Bunny (10 min) téléchargé en 21 s et lisible ; 8 s en 1080p H.264 OK.
  « Me at the zoo » a renvoyé une erreur 500 de YouTube (vidéo ancienne) : à surveiller.
- Installation complète de l'env : `requirements.txt`.

## 1er vrai test YouTube (17/12/2026) : Barça–Real 5-0 (2010), compilation de 20 min, 1080p
Lien : https://www.youtube.com/watch?v=27QRKSd7jXw (fichier : `telechargements/27QRKSd7jXw.mp4`, clips : `test_messi/`)
- Résultat : **5 buts sur 5**, score final 5-0 lu correctement (13 lectures de texte), chaque clip montre
  préparation -> but -> célébration (Xavi, Pedro, Villa, Villa, Jeffren). Durée totale : ~21 min sur CPU.
- Problèmes trouvés et corrigés :
  1. Téléchargement : YouTube coupait le son à 4 Mo quand vidéo + son sont demandés ensemble ; secours =
     vidéo puis son séparément, assemblés par ffmpeg. Après trop d'essais d'affilée, YouTube a répondu 503
     (blocage temporaire) : le fichier a été assemblé à la main à partir des morceaux déjà téléchargés.
  2. Score introuvable : il disparaît souvent dans une compilation, l'écart-type explosait. Maintenant :
     pixel « comme d'habitude » sur au moins 50 % des images.
  3. Score sur une ligne « FCB 4 - 0 RMA » mal lu (« 山 » pour 4). Secours : relire seulement la zone entre
     les deux noms d'équipe comme une seule ligne (« 4.0 », « 0·0 »).
  4. Faux ralenti : une autre action, même caméra, 55 s après le 4e but (ressemblance 0,88). Règle : un
     plan où le score TV est affiché est du direct, pas un ralenti.
- Vérifié aussi que 78653.mp4 donne toujours le même cadre de score et les mêmes lectures.

## Pour les terrains à 5
Pas de score à l'écran ni de commentateur : clips-studio le dit lui-même (`sports/core/clips.py`,
footage « sideline »), il ne trouve alors pas les buts de façon fiable. Il faudra notre propre détection.

## Moments forts d'interviews / de streams (18/12/2026) : `moments_forts.py`
```
C:\Users\Bonjour\anaconda3\envs\clips-buts\python.exe moments_forts.py --video "<lien ou fichier>" --nombre 5
```
Étapes, tout en local et gratuit :
1. `clips_buts/transcription.py` : Whisper `small` (faster-whisper, CPU int8), instant de chaque mot.
   Mise en cache dans `<vidéo>.transcription-small.json`. Lent sur ce PC (plusieurs minutes pour 10 min de son).
   Noms propres parfois faux (« Ika Kazilias » = Casillas, « Tony Gross » = Kroos). Darija mal comprise.
2. `clips_buts/moments.py` : Ollama `qwen3:4b` lit la transcription par morceaux de 4 min, phrases numérotées ;
   il rend des numéros de phrases (pas des secondes), 15-60 s, note /10, titre. 3 essais si Ollama plante,
   et lance `ollama serve` tout seul s'il n'est pas démarré.
3. `clips_buts/rendu_interview.py` : cadrage plan par plan (1 personne -> on la suit ; plusieurs qui tiennent
   dans le cadre -> ensemble ; sinon celle dont la tête bouge le plus si c'est net (x1,6) ; sinon image
   entière sur fond flou). Sous-titres 3 mots max, majuscules, mot prononcé en jaune (police Segoe UI Black).
   Titre de l'IA en haut (4 premières s en plein cadre, tout le clip en image entière).
- 1er test : `JOQCRIdEcKs` (émission CBS, Müller / Henry / Tuchel, 9 min 38, anglais) -> `test_moments/`.
  Bons choix : 1 (150e match), 2 (Henry complimente Müller), 5 (vidéos de troll, rires). Moyens : 3 et 4
  (analyse tactique de Tuchel, peu virale). Le petit modèle 4B juge moyennement ce qui est drôle.
- Limites : « qui parle » par le mouvement de la tête n'est pas fiable (le journaliste gesticule plus que
  Müller) -> image entière quand c'est douteux. Mieux : mouvement des lèvres (repères du visage) ou
  reconnaissance des voix. Sous-titres arabes (droite à gauche) pas encore gérés.
- Attention : lancer les longs traitements avec Start-Process (programme indépendant) : la fermeture de
  l'application Claude tue les commandes lancées depuis le chat.

## Cadrage des buts : le cadre lâchait le ballon (retour de l'utilisateur, 18/12/2026)
- Mesure sur le but 1 du Barça–Real (42 images) : yolo11n 13/42 ballons vus, yolo11s 21/42 (0,5 s/image
  au lieu de 0,2), yolo11n sur 2 morceaux d'image 23/42 (0,7 s). -> `clips_buts.py` utilise yolo11s par défaut.
- `cadrage.cibles` : un ballon perdu moins de 3 s (TROU_MAX) entre deux positions sûres du même plan est
  relié en ligne droite, au lieu de sauter sur le groupe de joueurs après 1 s.
- Pas encore revérifié sur une vraie vidéo (l'utilisateur teste lui-même).

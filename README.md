# NeuroLex RAG — IA générative et droit d’auteur

## Thème

**IA générative et droit d’auteur dans les arts visuels et la musique : cadre juridique français et européen.**

### Délimitation

Le corpus porte sur deux moments distincts :

1. **L’entrée** : collecte, fouille de textes et de données (TDM), reproduction d’œuvres et réserves exprimées par les titulaires de droits lors de l’entraînement ou de l’analyse de corpus.
2. **La sortie** : originalité et protection d’une création assistée ou générée par IA, reprise d’éléments d’œuvres visuelles ou musicales, droits des auteurs et titulaires de droits voisins.

Le périmètre couvre le droit de l’Union européenne et sa mise en œuvre en France. Il privilégie les textes officiels et décisions de justice, complétés par des ressources institutionnelles. Les décisions sélectionnées précèdent pour la plupart l’IA générative : elles servent à étudier les critères généraux du droit d’auteur et **ne sont pas présentées comme des décisions portant directement sur l’IA**.

Sont exclus de ce premier corpus : le droit des marques et des brevets, la protection des données personnelles, les questions de responsabilité générale des plateformes, ainsi que les législations hors UE sauf les textes internationaux de référence de l’OMPI.

## Besoin auquel répondra le RAG

Permettre à un étudiant ou à un professionnel de retrouver, à partir de sources citées, les règles et décisions utiles pour comparer le traitement juridique :

- des œuvres utilisées pour entraîner ou alimenter un système génératif ;
- des œuvres visuelles et musicales produites avec assistance ou par génération ;
- des obligations de transparence et de respect du droit d’auteur applicables aux modèles d’IA à usage général dans l’UE.

Le RAG devra distinguer le texte contraignant, l’interprétation jurisprudentielle et les ressources d’information. Il devra signaler l’absence de réponse dans le corpus plutôt que déduire une règle non sourcée.

## Livrables préparés pour cette étape

- `cadrage.md` : périmètre, axes et limites.
- `sources.csv` : registre de 25 ressources, avec URL, référence, format en ligne et chemin cible.
- `questions.md` : 10 questions de validation ciblant des sources et dispositions précises.
- `questions_generales.md` : 10 questions de synthèse formulées sans référence juridique préalable.
- `check_corpus.py` : contrôle local des fichiers, du nombre de documents et des formats requis.

## État de collecte et audit

Le registre comporte 25 ressources. **22 sources primaires sont disponibles dans `data/raw`** : 18 HTML et 4 PDF. Une fiche éditoriale interne (S27, TXT) complète ces sources comme aide à la recherche, sans valeur normative. En complément des sources initiales, trois documents ont été ajoutés : deux rapports du CSPLA sur les productions d’IA générative et la loi applicable aux modèles commercialisés dans l’UE, ainsi que le chapitre Copyright du code de pratique européen pour les modèles d’IA à usage général. Les deux ressources Légifrance (S07 et S08) restent indisponibles par collecte automatisée (HTTP 403) et ne sont pas incluses dans les traitements.

**État du contrôle automatique :** `check_corpus.py` vérifie de 20 à 50 documents locaux, sans imposer que tous les formats soient présents. Le corpus comprend 22 sources primaires locales et la fiche de synthèse S27 (18 HTML, 4 PDF et 1 TXT). S07 et S08, deux ressources Légifrance utiles pour le droit français, restent indisponibles (HTTP 403) et ne sont pas incluses dans les traitements.

Les fichiers de `data/raw/`, `data/clean/`, `data/vectors/` et `data/chroma/` ne sont pas versionnés : ils contiennent les documents sources ou leurs extraits/données dérivées, dont les droits de redistribution ne sont pas établis ici. Après un clone, récupérez les sources autorisées listées dans `sources.csv` et placez-les dans leurs chemins cibles avant de lancer le pipeline. Ne publiez pas non plus `data/chat_history.sqlite3`, qui peut contenir des conversations personnelles.

Les textes et décisions sont proposés pour un usage pédagogique et de recherche. Cette sélection n’est ni un avis juridique ni une conclusion sur la licéité d’un modèle ou d’un usage particulier.

## Avancement jusqu’à l’étape 2

Le corpus contient 22 sources primaires et la fiche interne S27 sous `data/raw/`. La présence de DOCX n’est pas obligatoire ; les anciens identifiants S22 et S23 réservés à des copies converties ne sont pas réutilisés. Les nouvelles sources institutionnelles portent les identifiants S24 à S26. S27 est une synthèse éditoriale d’aide à la recherche, non une source juridique. Les deux ressources Légifrance S07 et S08 restent indisponibles (HTTP 403) et sont exclues des traitements, avec un avertissement explicite.

Le pipeline `parse.py` extrait PDF, HTML, DOCX et TXT, filtre les éléments de présentation, normalise les espaces et les césures, puis écrit un JSON par document sous `data/clean/` avec le texte et ses métadonnées. Pour les PDF, il conserve aussi les plages de caractères associées à chaque page.

```powershell
python -m pip install -r requirements.txt
python check_corpus.py
python -m unittest discover -s tests
python parse.py
```

Le pipeline a pour objectif de traiter chaque fichier disponible ; toute source marquée comme inaccessible est mentionnée dans sa sortie et n’est pas présentée comme traitée. Les JSON sont des données dérivées, les fichiers de `data/raw/` restent inchangés.

## Étape 3 : chunking et vectorisation locale

`vectorize.py` découpe chaque source originale en passages d’environ 800 caractères, avec un chevauchement visé de 80 caractères, en privilégiant les limites de phrase et de paragraphe. Cette taille par défaut permet de respecter la limite du modèle même avec les rapports PDF denses ajoutés au corpus. Pour les phrases exceptionnellement longues, les virgules, points-virgules et deux-points servent aussi de points de découpage afin d’éviter les débuts de passage au milieu d’une proposition. Pour les passages PDF, les métadonnées incluent la page (`page`) et ses bornes (`page_start`, `page_end`), y compris lorsqu’un passage traverse plusieurs pages. Le modèle multilingue `paraphrase-multilingual-MiniLM-L12-v2` calcule ensuite des embeddings de 384 dimensions sur CPU, avec une limite de 384 tokens vérifiée avant calcul pour éviter la troncature silencieuse. Les poids du modèle sont téléchargés au premier lancement ; le texte du corpus reste traité localement.

```powershell
python -m unittest discover -s tests -v
python vectorize.py
python evaluate_vectors.py
```

Le résultat est enregistré dans `data/vectors/` : `vectors.npy` contient les vecteurs normalisés et `chunks.json` contient le texte des passages, leur source et leurs offsets. Les résultats historiques de rappel sur les 10 questions spécifiques (7/10 en vectoriel avec 300/30, 500/50 et 8/10 avec 1 000/100) concernent l’ancien corpus. Ils ne mesurent ni la recherche dans les nouveaux documents ni la capacité à répondre aux questions générales; relancez la vectorisation et l’évaluation après toute modification du corpus. La mesure de rappel vérifie la source retrouvée, pas l’exactitude juridique de la réponse.

Par exemple, pour comparer le rappel des sources attendues par les 10 questions avec des passages plus courts, produisez un jeu distinct puis évaluez-le :

```powershell
python vectorize.py --chunk-size 300 --overlap 30 --output-dir data/vectors_300_30
python evaluate_vectors.py --vectors-dir data/vectors_300_30
```

### Étape 4 — partie 1 : stockage vectoriel persistant

`store_vectors.py` charge les vecteurs et les passages de l’étape 3 dans une collection Chroma persistante, avec les textes et leurs métadonnées de source. Il reconstruit uniquement la collection `neurolex` afin que les réindexations ne conservent pas d’anciens passages. La base générée sous `data/chroma/` est ignorée par Git.

```powershell
python -m pip install -r requirements.txt
python store_vectors.py
```

Cette première partie prépare le stockage local, exposé par l’API ci-dessous.

### Étape 4 — partie 2 : API REST

`api.py` expose trois endpoints FastAPI sur la collection Chroma persistante :

- `POST /index` reconstruit la collection à partir de `data/vectors/chunks.json` et `vectors.npy`.
- `GET /stats` indique si la collection existe, le nombre de passages indexés et le modèle utilisé.
- `POST /search` vectorise une question avec le même modèle que l’étape 3 et renvoie les passages les plus proches, leur distance et leurs métadonnées de source (dont la page pour S09).

L’API refuse les questions vides ou trop longues pour éviter une troncature silencieuse. Les routes interactives et le schéma des requêtes sont disponibles dans `/docs`.

```powershell
python -m pip install -r requirements.txt
uvicorn api:app --reload
```

Après le démarrage, ouvrez `http://127.0.0.1:8000/docs`, appelez `POST /index`, puis testez `GET /stats` et `POST /search`.

### Étape 5 — recherche sémantique et RAG local

`POST /search` et `POST /chat` combinent le classement vectoriel avec BM25 (mots exacts), fusionnent leurs rangs et privilégient le passage d'une disposition lorsqu'une question nomme précisément son texte et son article. Si l'en-tête d'un article apparaît au milieu d'un passage, la recherche peut prendre le passage suivant comme point de départ. Pour `/chat`, les passages principaux sous le seuil de similarité cosinus `0.3` sont écartés. Pour les questions sans référence à un article, le système examine davantage de candidats et privilégie un passage principal par document afin de faciliter la synthèse multi-sources; des passages complémentaires du document le mieux classé et des passages voisins peuvent ensuite être ajoutés. Lorsqu'un passage contient aussi le titre de l'article suivant, seul le texte qui précède ce titre est conservé. Le paramètre `k` (1 à 10, 4 par défaut) détermine le nombre de passages principaux, pas ces compléments. Les questions générales bénéficient ainsi de plusieurs sources possibles, sans garantie que les documents nécessaires soient tous retrouvés.

Pour l’essai de vitesse en cours, le modèle configuré est `qwen2.5:3b`, avec une température nulle et une réponse JSON contrainte par schéma. `qwen2.5:7b` avait donné des réponses généralement plus fiables, mais plus lentes sur la machine de développement. Les références non fournies au modèle sont rejetées. Cette validation confirme seulement que les références existent parmi les passages envoyés, pas que chaque affirmation est réellement démontrée par eux.

L’ajout de documents ne réentraîne pas `qwen2.5:7b` ni le modèle d’embeddings : il faut réextraire le texte, recalculer les embeddings, puis reconstruire l’index vectoriel. Après l’ajout de sources, exécutez `python parse.py`, puis `python vectorize.py`, et appelez `POST /index` dans l’API. Les questions générales ajoutées dans `questions_generales.md` nécessitent une vérification de réponse et de citations, pas seulement la mesure de rappel des questions spécifiques.

Installer Ollama, télécharger le modèle une fois, puis lancer l’API :

```powershell
ollama pull qwen2.5:3b
uvicorn api:app --reload
```

Dans `/docs`, testez `POST /chat` avec :

```json
{
  "question": "Quelles conditions l'article 3 de la directive (UE) 2019/790 fixe-t-il pour l'exception de fouille de textes et de données au bénéfice des organismes de recherche et des institutions du patrimoine culturel ?",
  "k": 1
}
```

Évaluez le rappel des sources en comparant la recherche vectorielle et la recherche hybride sur les 10 questions :

```powershell
python evaluate_vectors.py --top-k 10
```

Cette mesure vérifie que le document attendu se trouve dans les résultats, pas que la réponse générée est exacte. Vérifiez aussi les réponses aux 10 questions de `questions.md`, les 10 questions de synthèse de `questions_generales.md` et une question dont la réponse est absente du corpus. Pour les questions générales, vérifiez que les sources provenant de documents différents sont effectivement citées, et que les rapports du CSPLA et le code de pratique sont présentés selon leur statut (analyses institutionnelles et outil volontaire, pas textes contraignants).

Sur les 10 questions du projet, le rappel des sources attendues au top-10 est passé de 8/10 avec les seuls vecteurs à 10/10 avec le classement hybride. Ce résultat mesure le document retrouvé, pas la précision juridique de la réponse ni la position exacte du passage pertinent.

Les essais réels de `/chat` ont montré que `qwen2.5:7b` formule mieux plusieurs réponses générales que `qwen2.5:3b`, notamment sur les sorties entièrement synthétiques, les retouches humaines et la portée du règlement IA. Ils ont aussi révélé des limites persistantes : refus sur certaines questions, citations parfois mal alignées avec l’affirmation, et réponse trop affirmative sur le coautorat. La question de la ressemblance doit être vérifiée dans les sources primaires. Le RAG reste un prototype pédagogique : ne présentez pas ses réponses comme un avis juridique et vérifiez les passages cités.

Le seuil et la qualité des réponses restent à contrôler. Le prompt, la recherche hybride et l'ajout de passages voisins réduisent certains risques d'hallucination et de contexte incomplet, sans les éliminer. Ce prototype ne constitue pas un outil de conseil juridique.

### Étape 6 — interface de chat

`app.py` fournit une interface Streamlit de chat reliée à l’API REST locale, dans un thème sombre sobre à typographie éditoriale. Les conversations et leurs messages sont enregistrés localement dans `data/chat_history.sqlite3`; l’utilisateur peut en créer de nouvelles et rouvrir les précédentes. Le curseur `k` sélectionne le nombre de passages utilisés (1 à 10, valeur initiale 4). Chaque réponse affiche les sources citées : fichier, proximité, extrait et page PDF lorsqu’elle est disponible. Les erreurs HTTP et l’indisponibilité de l’API sont affichées dans l’interface.

Lancer l'API et l'interface dans deux terminaux distincts depuis ce dossier. Vérifier d'abord que le corpus est indexé avec `POST /index` dans `http://127.0.0.1:8000/docs`.

```powershell
uvicorn api:app --reload
```

```powershell
streamlit run app.py
```

L’interface s’ouvre normalement sur `http://localhost:8501` et appelle l’API à l’adresse locale `http://127.0.0.1:8000`. L’historique des conversations est persistant localement; les messages précédents ne sont pas ajoutés au contexte du modèle.

### Étape 7 — dataviz et analyse exploratoire

L’onglet **Analyse** de l’interface Streamlit présente trois indicateurs interactifs à partir des données locales :

- un graphique en anneau sur la répartition des documents nettoyés par format ;
- un diagramme horizontal des mots-clés les plus fréquents dans les passages ;
- un histogramme des longueurs des passages en caractères.

Le calcul lit `data/clean/*.json` et `data/vectors/chunks.json`; il ne nécessite ni nouvelle vectorisation ni appel à Ollama. Lancez ensuite l’interface avec `streamlit run app.py` et sélectionnez l’onglet Analyse pour contrôler la diversité, les termes dominants et le découpage du corpus.

### Étape 8 — recette, évaluation et démonstration

#### Installation locale (Windows PowerShell)

Depuis la racine du projet, créez un environnement virtuel et installez les dépendances :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Le premier calcul des embeddings peut télécharger les poids de `paraphrase-multilingual-MiniLM-L12-v2`. Installez Ollama, puis récupérez le modèle de génération choisi pour la démonstration :

```powershell
ollama pull qwen2.5:3b
```

Le corpus, les embeddings, Chroma et l’historique restent locaux. Ils ne sont pas fournis dans le dépôt; après un clone, il faut d’abord obtenir les fichiers sources listés dans `sources.csv` et les placer dans `data/raw/`. Il faut aussi une connexion Internet lors de la première installation des dépendances et du téléchargement des modèles. Les deux ressources Légifrance S07 et S08 sont toujours absentes (HTTP 403); le périmètre français doit donc être présenté avec cette réserve.

#### Préparer et lancer l’application

Après avoir placé au moins 20 fichiers sources autorisés sous les chemins indiqués dans `sources.csv`, exécutez le pipeline dans cet ordre :

```powershell
python check_corpus.py
python parse.py
python vectorize.py
python store_vectors.py
```

Ne relancez pas `vectorize.py` pour l’usage normal : les poids sont volumineux et le calcul des 5 159 passages peut prendre du temps. Démarrez ensuite l’API dans un premier terminal :

```powershell
python -m uvicorn api:app --reload
```

Ouvrez `http://127.0.0.1:8000/docs`, appelez `POST /index` après une nouvelle vectorisation, puis vérifiez `GET /stats`. Dans un deuxième terminal, activez le même environnement virtuel et lancez l’interface :

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

L’application est accessible sur `http://localhost:8501`. L’API appelle Ollama localement sur le port 11434 et utilise `qwen2.5:3b` avec température nulle.

#### Tests et évaluation

Les tests unitaires et d’interface s’exécutent sans Ollama :

```powershell
python -m unittest discover -s tests -v
```

La mesure de rappel documentaire compare le classement vectoriel au classement hybride sur les dix questions spécifiques :

```powershell
python evaluate_vectors.py --top-k 10
```

Avec les données présentes (800 caractères par passage, chevauchement de 80, 5 159 passages), le rappel de la source attendue est de **8/10 au top-10 vectoriel** et **10/10 au top-10 hybride**. Ce score concerne la présence de la source dans les résultats, pas la justesse de la réponse.

Pour exécuter les dix questions sur la chaîne réelle API + Ollama et vérifier que la source attendue est citée et que les numéros de citations correspondent aux sources renvoyées, gardez l’API démarrée puis lancez :

```powershell
python evaluate_rag.py
```

Les réponses sont affichées pour une relecture manuelle. L’outil ne prétend pas mesurer automatiquement la vérité juridique ni vérifier que chaque citation étaye l’affirmation voisine : ces deux contrôles restent humains. Avant la présentation, vérifiez les dix réponses contre les textes ou décisions primaires et notez les réponses absentes ou les citations mal alignées.

**Résultat de recette du 10 décembre 2026**, avec `qwen2.5:3b` : 10/10 sources attendues présentes parmi les citations, 10/10 correspondances entre les numéros cités et les sources renvoyées, 0 abstention. La relecture a néanmoins relevé des réponses à corriger avant de les présenter comme fiables : la réponse à Infopaq ajoute un détour sur les logiciels et n’explicite pas le critère propre aux extraits de onze mots; celle sur *Cofemel* rapproche la décision de la génération par IA sans distinguer clairement cette extrapolation du contenu de l’arrêt; celle sur *Pelham* mêle le droit de reproduction et l’exception de citation. Le score automatique ne détecte pas ces défauts. Pour les questions juridiques, reformulez les réponses à partir du passage primaire cité et vérifiez les citations affirmation par affirmation; le modèle `qwen2.5:7b` est une piste déjà testée, généralement plus fiable mais plus lente.

#### Déroulé conseillé pour la démonstration

1. Présenter le besoin et les limites du corpus, notamment l’absence des sources S07/S08.
2. Montrer `/stats`, puis faire une recherche `/search` sur l’article 3 de la directive (UE) 2019/790.
3. Poser dans le chat une question ciblée avec une référence juridique et une question de synthèse mobilisant plusieurs sources; ouvrir les extraits cités et la page PDF lorsqu’elle existe.
4. Montrer l’onglet **Analyse**, puis créer une nouvelle conversation et vérifier que l’historique local fonctionne.
5. Présenter le rappel hybride de 10/10 en précisant qu’il ne constitue pas une mesure d’exactitude juridique.

Le RAG est un prototype pédagogique de recherche et de synthèse, pas un outil de conseil juridique. Les règles et les sources doivent être vérifiées à la date d’utilisation.

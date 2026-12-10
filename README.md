# NeuroLex RAG

### IA générative et droit d’auteur — droit français et européen

NeuroLex est une application locale de recherche documentaire et de synthèse juridique. Elle permet d’interroger un corpus organisé de textes, de décisions et de ressources institutionnelles, puis de consulter les passages cités dans les réponses.

## Présentation

Le projet explore deux volets complémentaires :

- **Entraînement des modèles** : fouille de textes et de données, accès aux œuvres et réserves des titulaires de droits.
- **Contenus générés** : originalité, contributions humaines, réutilisation d’œuvres et droits des auteurs et titulaires de droits voisins.

Le corpus rassemble des ressources françaises et européennes sur le droit d’auteur appliqué aux arts visuels, à la musique et aux modèles d’intelligence artificielle. Le registre de **25 ressources** est disponible dans [`sources.csv`](./sources.csv).

## Fonctionnalités

- Extraction et préparation de documents HTML, PDF, TXT et DOCX.
- Découpage des textes en passages et création d’embeddings multilingues.
- Recherche hybride combinant similarité vectorielle et correspondance lexicale.
- Chat local avec citations numériques, références et extraits consultables.
- Interface Streamlit avec historique des conversations.
- Tableau de bord exploratoire sur les formats, termes et longueurs des passages.
- Abstention lorsque les sources récupérées ne permettent pas de répondre ou lorsque le sujet hors périmètre est identifié.

## Architecture

```mermaid
flowchart LR
    A[Sources documentaires] --> B[parse.py]
    B --> C[vectorize.py]
    C --> D[ChromaDB]
    D --> E[API FastAPI]
    E --> F[Recherche hybride]
    E --> G[Ollama · Qwen 2.5 7B]
    E --> H[Interface Streamlit]
    H --> I[Chat et analyse]
```

| Composant | Rôle |
|---|---|
| `parse.py` | Extraction et normalisation des documents |
| `vectorize.py` | Découpage et calcul des embeddings |
| `store_vectors.py` | Chargement des passages dans ChromaDB |
| `retrieval.py` | Recherche vectorielle, BM25 et fusion des résultats |
| `api.py` | Endpoints de recherche, indexation et chat |
| `app.py` | Interface de conversation et tableau de bord |

### Technologies

Python · FastAPI · ChromaDB · Sentence Transformers · Ollama · Qwen 2.5 7B · Streamlit

## Installation

Depuis la racine du dépôt, créez un environnement virtuel et installez les dépendances :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Placez les fichiers documentaires sous les chemins indiqués dans `sources.csv`, puis préparez le corpus :

```powershell
python check_corpus.py
python parse.py
python vectorize.py
python store_vectors.py
```

Téléchargez le modèle de génération et lancez l’API :

```powershell
ollama pull qwen2.5:7b
python -m uvicorn api:app --reload
```

Dans un second terminal, activez l’environnement et démarrez l’interface :

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

L’application est disponible sur `http://localhost:8501`. La documentation interactive de l’API se trouve sur `http://127.0.0.1:8000/docs`.

## API

| Méthode et route | Fonction |
|---|---|
| `POST /index` | Indexe les passages préparés dans ChromaDB |
| `GET /stats` | Affiche l’état et le volume de l’index |
| `POST /search` | Recherche les passages pertinents |
| `POST /chat` | Génère une réponse accompagnée de ses sources |

Exemple de requête à `POST /chat` :

```json
{
  "question": "Est-ce légal d’entraîner une IA sur des images trouvées en ligne ?",
  "k": 4
}
```

## Évaluation

Les questions sont regroupées dans deux jeux complémentaires :

- [`questions.md`](./questions.md) : 12 questions ciblant des textes et décisions précis.
- [`questions_generales.md`](./questions_generales.md) : 10 questions de synthèse sans référence juridique préalable.

Exécutez les tests automatisés :

```powershell
python -m unittest discover -s tests -v
```

Évaluez le rappel documentaire et les réponses de l’API :

```powershell
python evaluate_vectors.py --top-k 10
python evaluate_rag.py
```

## Démonstration

1. Vérifier l’index avec `GET /stats`.
2. Rechercher une disposition avec `POST /search`.
3. Poser une question sur l’entraînement des œuvres, puis ouvrir les passages cités.
4. Afficher l’historique d’une conversation et l’onglet **Analyse** dans Streamlit.

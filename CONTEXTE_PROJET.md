# CONTEXTE_PROJET.md — RAG multimodal agentique (à lire en entier avant toute action)

> Document de passation. Rôles : **Claude Code = orchestrateur** (planifie, valide, relit, décide).
> **Antigravity = sous-agent** (exécute les tâches précises qu'on lui confie, puis rend compte).
> Dernière mise à jour : 2026-12-10.

---

## 1. Qui, quoi, pourquoi

- **Utilisateur** : étudiant ingénieur en IA (EMSI, 5IIR). Travail rendu pour le cours du Pr. Youssfi.
- **Sujet** : TP « RAG Multimodal Agentique » sur l'article *Attention Is All You Need* (édition NIPS 2017, 11 pages et 3 tableaux).
- **Livrable** : un notebook Jupyter en **français**, avec une cellule Markdown « Interprétation » après chaque cellule de code, plus un export PDF et un compte rendu (synthèse en fin de notebook).
- **Langue** : tout texte destiné à l'étudiant (Markdown, commentaires, explications) est en français. Les requêtes envoyées à l'outil de recherche sont en **anglais** (le document est en anglais).

## 2. Énoncé (7 étapes)

1. Extraire le texte (par page) et les images du PDF.
2. Embeddings multimodaux CLIP (open_clip ViT-B-32, poids `laion2b_s34b_b79k`), vecteurs normalisés.
3. Indexation ChromaDB, identifiant de document SHA-256 (gestion des réindexations), métadonnées (type, page, chemin de l'image).
4. Recherche par similarité cosinus, requête texte OU image, k meilleurs résultats.
5. Encapsuler la recherche dans un outil `retriever_tool` pour un agent (description soignée).
6. Agent ReAct avec LangGraph : MIND (LLM) + BODY (outil), graphe composé et compilé.
7. Tests de requêtes multimodales complexes et analyse du comportement de l'agent.

## 3. Arborescence et emplacement définitif (`~/dev/rag-mm-ag`)

> **Emplacement de travail définitif** : `~/dev/rag-mm-ag` (hors `~/Documents` / iCloud Drive). Le dossier d'origine sous `~/Documents` a été laissé intact et ne doit pas être utilisé pour exécuter de code (`dataless` / `Errno 60`).

```
~/dev/rag-mm-ag/
├── rag_multimodal_agentique.ipynb   # LE livrable final exécuté et interprété (62 cellules)
├── rag_multimodal_agentique.pdf     # export PDF à jour (26 pages, 10 figures embarquées)
├── pdfs/attention is all you need.pdf   # source
├── resultats_pdf/                   # généré (gitignoré) : textes/page_XXX.txt, images/page_XXX_image_<xref>.png, texte_complet.txt
├── chroma_db/                       # généré (gitignoré) : base ChromaDB persistante
├── _backup/                         # sauvegardes horodatées + copie d'exécution _run (gitignoré)
├── pyproject.toml, uv.lock, .python-version (3.11), .gitignore
├── .venv/                           # environnement uv local hors iCloud (gitignoré)
└── CONTEXTE_PROJET.md               # ce fichier
```

Environnement : macOS (Darwin), CPU uniquement, Python 3.11, géré par **uv** (`uv sync`, `uv run`). Kernelspec utilisateur enregistré : `ragvenv` (`~/Library/Jupyter/kernels/ragvenv`).
Dépendances clés : chromadb, open-clip-torch, torch, pymupdf, pillow, langchain(-core/-ollama/-text-splitters), langgraph, ipykernel, ipywidgets, matplotlib ; dev : nbconvert, nbformat.
LLM locaux via **Ollama** (tous trois installés et vérifiés via `ollama list`) : `qwen3:8b` (agent), `qwen2.5vl:3b` (description d'images) et `mxbai-embed-large` (second index texte).

## 4. Architecture réelle du notebook (état final — 62 cellules, indices 0-based)

| Étape | Cellules | Contenu réel |
|---|---|---|
| Config | 1 | imports ; `PDF_PATH`, `SORTIE="resultats_pdf"`, `TEXT_DIR`, `IMAGE_DIR` |
| 1 Extraction | 4 | PyMuPDF : `get_text(sort=True)` par page, images avec masque alpha composées sur fond blanc, légendes « Figure N: » capturées et rattachées aux images (marqueur left/right si 2 images sur la page). Résultat : **11 pages, 3 images** (`page_003_image_94.png` architecture ; `page_004_image_102.png` et `_104.png` = Scaled Dot-Product / Multi-Head). |
| 2 CLIP | 7, 10 | `encoder_textes`, `encoder_image` (padding carré blanc via `en_carre` pour éviter le CenterCrop), vecteurs normalisés ; découpage `RecursiveCharacterTextSplitter` en **70 tokens CLIP, chevauchement 15** (CLIP lit 77 tokens max). |
| 3 Chroma | 13 | `PersistentClient("chroma_db")`, collection `rag_multimodal` (cosinus). `document_id` = SHA-256 **complet** du PDF. `indexer()` supprime par `where={"pdf":...}` puis upsert par lots de 64. Assertion d'idempotence. 182 textes + 3 images. |
| 4 Recherche | 16, 19, 22 | `rechercher(texte=None, image=None, type_resultat=None, k=3)` (XOR texte/image), renvoie dicts `{...métadonnées, contenu, score=1-distance}` ; `afficher_resultats`. |
| 4 bis | 25, 28 | **Second index texte** `rag_texte` avec `mxbai-embed-large` (Ollama), 46 fragments de 1200 caractères (chevauchement 200), `rechercher_texte(requete, k=4)`. Comparaison mesurée sur 12 questions : top 5 = **12/12 (`mxbai`) contre 9/12 (CLIP)**. |
| 5 Outil | 31 | VLM `qwen2.5vl:3b` (`num_predict=300`, `repeat_penalty=1.15`, cache dict) décrit les images. `retriever_tool(requetes: list[str], chemin_image="", type_resultat="tous")`, `response_format="content_and_artifact"`. Erreurs **renvoyées**, pas levées. |
| 6 Agent | 34 | `ChatOllama("qwen3:8b", temperature=0, reasoning=False, num_ctx=16384).bind_tools`. Graphe `StateGraph(MessagesState)` : START→agent, `tools_condition`, tools→agent ; `compile()`. Prompt système `CONSIGNES` en anglais, réponses en français. |
| 7 Tests | 37-52 | `interroger(question)` ; Tests 1 à 4 (hybride texte+figure, image en entrée, multi-parties, hors document capitale du Maroc) + tableau récapitulatif. |
| 7 bis Tests complémentaires | 53-55 | `executer`, `analyser` (isolant le dernier tour depuis le dernier `HumanMessage` et affichant `(thread : N messages)`), `TESTS` à 4 cas : salutation, hyperparamètres (`N=6`, `d_model=512`, `d_ff=2048`, `h=8`), information absente hors périmètre (GPT-4 / MMLU, 0 appel), information absente dans le sujet (ROUGE / CNN/DailyMail, 1 appel + auto-correction) + cellule `**Interprétation.**`. |
| 7 ter Bonus mémoire | 56-58 | `InMemorySaver` + `thread_id="conversation-1"` : suivi sur 2 tours (« Combien de têtes... » → 8, puis « Et quelle est la dimension de chaque tête ? » → 64, 8 messages conservés) + cellule `**Interprétation.**`. |
| Conclusion | 59-61 | Synthèse, difficultés rencontrées (incluant la note iCloud `dataless` / `Errno 60`), résultats (incluant le bilan des nouveaux tests et de la mémoire) et limites. |

## 5. Écarts connus avec la formulation initiale de l'étudiant

L'étudiant avait collé un brief décrivant d'autres choix (`chroma_pdf`, collection `pdf_clip_vit_b32`, `document_id` tronqué à 24 caractères, `rechercher_hybride`, `decrire_image` avec `lru_cache`, `retriever_tool(query, type_resultat, image_path, k)`, `AgentState(TypedDict)`, prompt système français à 10 règles, `poser_question`, `nettoyer`, 15 pages). Décision validée : **« Améliorer l'existant »** sans renommer ni refactorer les cellules existantes.

## 6. Où on en est et décisions prises (état au 2026-12-10 — PRÊT À RENDRE)

- **Diagnostic et migration (Tâches 1 & 1b)** : `~/Documents` étant synchronisé avec iCloud Drive sur un volume occupé à 94 %, macOS avait évincé 38 284 fichiers de `.venv` à l'état `dataless` (~0,85 fichier/s, source des `TimeoutError: [Errno 60]`). Projet copié hors `.venv` vers `~/dev/rag-mm-ag`, `.venv` reconstruit localement via `uv sync`, et modèle `mxbai-embed-large` réinstallé dans Ollama.
- **Arbitrages de l'orchestrateur appliqués (Tâche 3)** :
  - *Arbitrage A* : `analyser` ne mesure que le **dernier tour** (messages à partir du dernier `HumanMessage` inclus) et affiche `(thread : N messages)` ; ajout d'un 4e cas `"information absente dans le sujet"` (score ROUGE sur CNN/DailyMail) après le cas GPT-4/MMLU conservé tel quel.
  - *Arbitrage B* : code de la cellule bonus mémoire (`InMemorySaver`) conservé tel quel.
  - *Arbitrage C* : Markdown d'introduction mis à jour (« Quatre cas » + distinction entre absence hors périmètre et absence dans le sujet après recherche).
- **Exécution et injection (Tâches 4 & 5)** : exécution complète de bout en bout sur un seul noyau `ragvenv` en **178,94 s (2 min 59 s)** sans aucune erreur (`0/20` cellules de code en erreur). Sorties existantes des cellules `0..52` préservées intégralement ; seules les sorties (`outputs` et `execution_count` 19 et 20) des deux nouvelles cellules de code ont été injectées dans `rag_multimodal_agentique.ipynb` (sauvegardes conservées dans `_backup/`, ajouté à `.gitignore`).
- **Interprétations, synthèse et PDF (Tâches 6, 7 & 8)** : ajout des deux cellules `**Interprétation.**` basées sur les sorties réelles, vérification complète des chiffres de la synthèse (aucun chiffre existant erroné), ajout d'une note sur iCloud Drive dans « Difficultés rencontrées » et d'une phrase récapitulative dans « Résultats ». Notebook validé par `nbformat.validate` (0 avertissement). Export PDF mis à jour dans `rag_multimodal_agentique.pdf` (**26 pages, 10 images**) via `nbconvert --to html` + Google Chrome headless (`xelatex` et `playwright` n'étant pas installés sur la machine).
- **Git** : rien n'a été commité ni copié vers le dossier iCloud d'origine (en attente de décision de l'orchestrateur et de l'étudiant).

## 7. Backlog résiduel

1. ~~Stabiliser l'environnement et migrer vers `~/dev/rag-mm-ag`~~ — **Fait**.
2. ~~Exécuter le notebook complet et injecter les nouvelles sorties~~ — **Fait**.
3. ~~Rédiger et insérer les deux interprétations Markdown~~ — **Fait**.
4. ~~Vérifier et compléter la synthèse finale~~ — **Fait**.
5. ~~Ré-exporter et vérifier `rag_multimodal_agentique.pdf`~~ — **Fait**.
6. **Relecture finale par l'orchestrateur**, puis commit éventuel et/ou recopie du livrable vers le dossier de rendu si l'étudiant le demande.

## 8. Règles permanentes

- Ne pas modifier les cellules existantes `0..52` sauf bug bloquant validé.
- Ne pas inventer de sorties ni d'interprétations : tout chiffre cité vient d'une exécution réelle.
- Pas de commande destructive (`rm -rf` sur `chroma_db/`, `resultats_pdf/`, `.venv`, ni `git reset/checkout/clean/stash`).
- Ne pas commiter, pousser, ni modifier le dossier iCloud d'origine sans demande explicite.
- Éditer le notebook uniquement via `nbformat` avec validation (`nbformat.validate`) et écriture atomique.

## 9. Pièges techniques documentés

- **iCloud Drive (`~/Documents`) et fichiers `dataless`** : éviction automatique lorsque le disque dépasse ~90 % → `Errno 60` au chargement de `.venv` et risques sur SQLite/ChromaDB. Toujours travailler dans `~/dev/rag-mm-ag`.
- **CLIP et texte long** : limite 77 tokens → second index `mxbai-embed-large` ; CLIP gardé pour les images et le cross-modal.
- **CenterCrop de CLIP** : coupe les figures larges → `en_carre` (padding blanc).
- **`ImageIPython` vs `PIL.Image`** : ne jamais écraser `Image`.
- **Images PDF avec masque alpha** : composer sur fond blanc.
- **Chemin d'image déformé par le LLM** : corrigé par regex `page_\d+_image_\d+\.png` dans l'outil.
- **Export PDF sans MacTeX/Playwright** : utiliser `nbconvert --to html` puis Google Chrome `--headless --no-pdf-header-footer --virtual-time-budget=12000 --print-to-pdf=...`.

## 10. Commandes utiles

```bash
cd ~/dev/rag-mm-ag
uv sync
ollama list
uv run jupyter lab
uv run jupyter nbconvert --to html rag_multimodal_agentique.ipynb --output /tmp/nb.html && \
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu \
  --no-pdf-header-footer --virtual-time-budget=12000 \
  --print-to-pdf="$PWD/rag_multimodal_agentique.pdf" "file:///tmp/nb.html"
git status
```

## 11. Données de référence

- Modèle de base du Transformer : N=6, d_model=512, d_ff=2048, h=8, d_k=d_v=64, dropout 0.1, label smoothing 0.1, warmup 4000, Adam, 8 GPU P100, BLEU EN-DE base 27.3.
- Figures : architecture (page 3), Scaled Dot-Product Attention et Multi-Head Attention (page 4).
- Question hors document : réponse sans outil (capitale du Maroc, GPT-4/MMLU) ; information absente dans le sujet (ROUGE CNN/DailyMail) : appel de l'outil puis constat d'absence (avec auto-correction observée sur `qwen3:8b` en `reasoning=False`).

## 12. Livraison

- **Date** : 2026-12-10.
- **Commits locaux sur `main` (non poussés)** :
  - `97aa212` (`97aa2129089585318da58c71e1a15fcca1c06546`) — *Ajoute ipywidgets et langchain aux dépendances* (`pyproject.toml`, `uv.lock`).
  - `6a5bcbc` (`6a5bcbca6670d7c5fd1b7da776cd2df71d73c625`) — *Ajoute les tests complémentaires et la mémoire LangGraph* (`rag_multimodal_agentique.ipynb`, `rag_multimodal_agentique.pdf`, `CONTEXTE_PROJET.md`, `.gitignore`).
- **Dossier de travail définitif** : `~/dev/rag-mm-ag`.
- **Dossier iCloud d'origine** (`~/Documents/Projets (déplacés du dossier perso)/rag_multimodal_agentique /rag-mm-ag/`) : utilisé uniquement comme **copie de sauvegarde des 3 fichiers livrables** (`rag_multimodal_agentique.ipynb`, `rag_multimodal_agentique.pdf`, `CONTEXTE_PROJET.md`), vérifiés par `shasum -a 256` (versions antérieures archivées dans `~/dev/rag-mm-ag/_backup/icloud_avant_copie/`).

## 13. MaintiDoc (première partie du projet)

Assistant documentaire pour techniciens de maintenance, dans le dossier `maintidoc/`, sur la branche `maintidoc`. Le notebook du TP n'est pas modifié.

- **Pile** : LlamaIndex, PGVector (PostgreSQL 17, port 5433), `mxbai-embed-large`, CLIP, `qwen3:8b` et `qwen2.5vl:3b` via Ollama, LangChain, Streamlit.
- **Documents** : chapitre 1 du manuel FAA-H-8083-30B (domaine public, accès technicien, document par défaut) et l'article du TP (accès public, tests de non-régression).
- **État au 31 décembre 2026** : 38 tests réussis ; bon passage dans les 5 premiers pour 12 questions sur 12 (manuel) et 16 sur 17 (article).
- **Point d'entrée** : `maintidoc/README.md`. Les choix sont dans `maintidoc/DECISIONS.md`, le suivi dans `maintidoc/JOURNAL.md`.
- **Suite** : `maintidoc/docs/PLAN_ETAPE2.md`.

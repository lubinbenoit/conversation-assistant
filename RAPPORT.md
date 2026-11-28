# Rapport : politiques de contexte pour un assistant conversationnel

Toutes les affirmations renvoient à un scénario de `scenarios/` et à son journal dans `logs/`.

**Configuration commune** (`config.toml`) : `gemma4:e4b`, `num_ctx = 4096`, `num_predict = 500`, `temperature = 0.2`, `seed = 42`, `think = "off"`, `recent_turns = 3`.

**Reproduire l'évaluation finale** : `bash run_eval.sh` (ou `run_eval.ps1` sous Windows). Chaque scénario `eval_*.yaml` est exécuté avec les trois politiques et produit `logs/<scénario>-<politique>.json`. Ce fichier contient le contexte envoyé au modèle (`messages`), l'état de la politique (`manager_state_before` / `manager_state_after`), la consommation de tokens et le coût de maintenance (`maintenance_calls`).

---

## 1. Conception de la politique `managed`

Dans la politique `managed`, les anciens messages sont sortis de la fenêtre de contexte. Les instructions de l'utilisateur sont extraites de chaque nouveau message (contraintes, préférences de forme, conventions de notation, marqueurs) et sont conservées dans la fenêtre de contexte avant les messages les plus récents. Par contre, les questions, les sujets étudiés et les faits sont écartés car ils n'ont pas besoin d'influencer les réponses futures. Ce critère maintient l'état petit et vérifiable. Il a aussi un prix, analysé en §4.

Représentation utilisée : Un dictionnaire `clé → instruction`. Chaque valeur est formulée comme une instruction autonome, avec sa condition d'application :

```json
{"recap_marker": "When the user asks for a study recap, end your response with the marker [GREEN]."}
```

Dans le dictionnaire de mémoire, chaque clé nomme le sujet d'une instruction (ex : recap_mark, example_format...).

**Mise à jour** des instructions (`update()` après chaque réponse) : On fait un appel séparé au modèle avec la mémoire actuelle et le dernier message utilisateur, puis il renvoie des opérations à effectuer pour modifier la mémoire, qui sont contraintes par un schéma JSON (`format=` dans Ollama) :

```
mémoire + dernier message  →  modèle →  {"operations": [add | replace | remove]}  →  validation Python  →  mise à jour mémoire
```

| Cas | Décision |
|---|---|
| `add` sur une clé existante | traité comme `replace` |
| `replace` sur une clé inconnue | traité comme `add` |
| `remove` sur une clé inconnue | ignoré |
| mémoire pleine | ajout refusé et signalé |
| JSON invalide ou tronqué | exception, remontée par l'application |

Bornes : 10 instructions au maximum, 300 caractères par instruction, et un coût de maintenance constant par tour, puisque seul le dernier message est analysé.

**Construction du contexte (`build()`).**

```
[message système + « Persistent user instructions: - … »]  +  [3 derniers tours complets]  +  [requête actuelle]
```

Le message système transformé conserve son `id`. Quand la mémoire est vide, le contexte est identique à celui de `recent_window`.

**Inspection.** `state()` expose `memory` et `last_operations`, c'est-à-dire les opérations réellement appliquées à ce tour. Chaque transition est donc visible dans l'inspecteur et dans les journaux.

## 2. Comparaison avec les politiques de référence

| | full_history | recent_window | managed |
|---|---|---|---|
| Contexte | toute la conversation | système + 3 tours + requête | idem + instructions retenues |
| Taille du contexte | croît sans limite | bornée | bornée (+ mémoire bornée) |
| Information ancienne | toujours présente | perdue après 3 tours | conservée si c'est une instruction |
| Coût supplémentaire | aucun | aucun | un appel de maintenance par tour |

**Croissance** (`context_growth`, 10 tours). Avec full_history, le contexte passe de 2 à 20 messages et de 80 à 842 tokens de prompt. Avec recent_window, il plafonne à 8 messages à partir du tour 4, avec environ 315 à 355 tokens.

**Ce que managed apporte** (`persistent_constraint`, contrainte posée au tour 1 et testée au tour 10) :

| Politique | Contrainte dans le contexte du T10 ? | Réponse au T10 | Prompt au T10 |
|---|---|---|---|
| full_history | oui (message d'origine) | des indices ✓ | 3 065 tokens |
| recent_window | non | la solution complète ✗ | 1 657 tokens |
| managed | oui (mémoire injectée) | des indices ✓ | 1 709 tokens + maintenance |

**Ce qu'il coûte.** Le tableau suivant donne le total des tokens de prompt sur l'évaluation finale :

| Scénario (tours) | full | recent | managed : principal + **maintenance** |
|---|---|---|---|
| fact_recall (7) | 3 104 | 2 147 | 2 113 + **4 180** |
| implicit_replacement (7) | 2 364 | 1 913 | 2 334 + **4 275** |
| persistence_multi (7) | 2 249 | 1 781 | 2 001 + **4 400** |
| permission_conflict (7) | 2 108 | 1 706 | 1 852 + **4 235** |
| temporary_instruction (6) | 1 896 | 1 646 | 1 763 + **3 636** |
| false_positive (6) | 1 610 | 1 397 | 1 525 + **3 647** |

- La maintenance coûte environ **600 tokens de prompt par tour, que la mémoire change ou non**. Il s'agit surtout du prompt de maintenance et de ses exemples. Elle génère environ 6 tokens quand rien ne change, et 30 à 45 lors d'une modification.
- Le prompt principal de managed ne dépasse celui de recent_window que de 20 à 50 tokens, qui correspondent à la mémoire injectée.
- Sur 6 à 7 tours, **managed est la politique la plus coûteuse** (environ deux fois full_history). Dans ces scénarios, full_history croît d'environ 90 tokens par tour. Son coût par tour ne dépasserait donc celui de managed (environ 1 000 tokens) qu'autour du 11e tour, et plus tôt avec des réponses longues. C'est une estimation, que nos scénarios courts ne mesurent pas directement.

## 3. Évaluation

Six scénarios courts (6 ou 7 tours), un comportement par scénario. L'information testée est sortie de la fenêtre au tour décisif, et le résultat attendu est écrit dans la `description` de chaque fichier. Les trois politiques sont exécutées avec la même configuration.

| Scénario | Comportement testé | full | recent | managed | Preuve (état / contexte) |
|---|---|---|---|---|---|
| `implicit_replacement` | remplacement **sans mot-clé** | Python | formules (préférence perdue) | **Python** | T1 `add example_format`, T3 **`replace`** sur la même clé |
| `persistence_multi` | deux consignes simultanées | η + TL;DR | η + TL;DR | η + TL;DR | deux clés en mémoire, mais **recent réussit sans elles** (voir ci-dessous) |
| `permission_conflict` | retrait formulé comme une permission | indice | indice | indice | T3 `remove`, mémoire vide |
| `temporary_instruction` | consigne valable **une seule réponse** | français jusqu'au bout | anglais au T6 | **français jusqu'au bout** | T1 `add answer_language` : condition perdue (§4) |
| `false_positive` | préférence d'un **tiers** | infère « pas de code » | pas de code | pas de code | T1 `add code_examples` : inférence rendue **permanente** |
| `fact_recall` | **fait** à rappeler (30 variables) | **31** ✓ | « je n'ai pas accès » | « je n'ai pas accès » | mémoire `{}` : un fait n'est pas une instruction |

**Ce qu'on observe sur l'ensemble des scénarios**

1. Managed fait mieux que recent_window quand une instruction ancienne compte (`implicit_replacement`, `persistent_constraint`), pour un contexte de taille équivalente.
2. Les transitions fonctionnent, même en paraphrase. Le remplacement implicite donne un `replace` sur la même clé, et l'annulation dans `state_invalidation` donne un `remove`.
3. Le choix de l'opération dépend de la formulation. Un retrait a donné `remove` dans `permission_conflict`, mais `replace` dans `my_invalidation` : la mémoire y contient alors « Provide full solutions to exercises. », une permission transformée en obligation. Le résultat final reste juste, mais l'état ne l'est pas.
4. Une bonne réponse ne prouve pas que l'information a été conservée. Dans `persistence_multi`, le contexte de recent_window au T7 ne contient plus les consignes. Pourtant, les tours 4 à 6 rejoués se terminent tous par « TL;DR: », et le modèle continue par imitation. η est en outre la notation que gemma utilise par défaut. Ce scénario ne départage donc pas les politiques, et seul le contexte permet de le voir.
5. Le modèle sur-applique certaines consignes indépendamment de la politique. Dans `state_replacement`, le marqueur réservé aux récapitulatifs apparaît à chaque réponse, avec full_history comme avec managed. Avoir l'information dans le contexte est nécessaire, mais pas suffisant.

## 4. Analyse d'échec

### Échec principal : `temporary_instruction`

L'utilisateur écrit au tour 1 : *« For your next answer only, reply in French. »* Avec managed, les réponses restent en français jusqu'au tour 6.

On remonte la chaîne à partir de la réponse :

1. **Réponse.** Le T6 est en français, ce qui est faux.
2. **Contexte du T6.** Le T1 est sorti de la fenêtre, mais le message système contient `- When answering, reply in French.` Le modèle applique correctement ce qu'on lui donne.
3. **État.** La valeur est fausse dès le T1 : `add answer_language : "When answering, reply in French."` La condition « next answer only » a disparu, et la consigne ponctuelle est devenue permanente.
4. **Cause.** Cette valeur est mot pour mot un exemple du prompt de maintenance (`answer_language`). Le petit modèle a recopié l'exemple le plus proche au lieu de transcrire la consigne réelle.

**Diagnostic** : l'information a été **mal retenue**. Le problème vient de l'extraction, pas de l'assemblage du contexte ni de l'usage qu'en fait le modèle.

Ce cas révèle deux choses sur la conception :

La mémoire n'expire jamais, une erreur d'extration reste en place pour tous les tours suivants et persiste indéfiniment. A l'inverse, recent_window, qui oublie par ancienneté, réussi à répondre en anglais au T6 ; les exemples du prompt de maintenance orientent fortement l'extraction. Ils doivent couvrir le cas « ne rien retenir » et ne pas ressembler aux cas réels.

### Échec de conception : `fact_recall`

La politique a fait exactement ce pour quoi elle a été conçue et c'est cette conception qui produit la mauvaise réponse. 

Tour 1 : l'utilisateur décrit son projet : « My dataset has 1200 examples and 30 input features, and I am training a linear regression model. »

Tours 2 à 6 : des questions de cours sans rapport

Tour 7 : « How many trainable parameters does my model have, including the bias? »

Le contexte du T7 ne contient pas « 30 input features », et la mémoire est restée `{}` à tous les tours. Le critère de rétention a exclu les faits par construction. Seul full_history répond juste (31 paramètres).

## 5. Limites et améliorations

**Ce qui fonctionne bien** : les instructions durables survivent à la fenêtre, les remplacements et les retraits sont détectés, y compris en paraphrase, la taille reste bornée, et chaque décision est visible dans `last_operations`.

**Ce qui reste peu fiable, et pourquoi**

| Limite observée | Élément de conception responsable |
|---|---|
| consigne ponctuelle mémorisée (`temporary_instruction`) | extraction par un petit modèle + exemples trop proches des cas réels + aucune expiration |
| sur-rétention : `false_positive`, et dans `persistent_constraint` des demandes ponctuelles (« use a scalar example… ») stockées comme règles | critère « instruction durable » difficile à appliquer pour le modèle |
| `remove` ou `replace` selon la formulation (`my_invalidation`) | l'opération est laissée au jugement du modèle |
| faits oubliés (`fact_recall`) | critère limité aux instructions |
| coût d'environ 600 tokens par tour, même sans changement | le prompt de maintenance complet est rejoué à chaque tour |

**Améliorations concrètes**

1. **Ajouter une portée explicite à chaque instruction** (`"scope": "next_answer" | "persistent"`) : la politique supprime elle-même une instruction `next_answer` après un tour, ce qui corrige `temporary_instruction` par le code.
2. **Revoir les exemples du prompt** : des exemples sans rapport avec le domaine, au moins un exemple « consigne ponctuelle → `[]` » et un exemple « préférence d'un tiers → `[]` ».
3. **Interdire l'encodage d'une permission comme une obligation**, avec une règle et un exemple, pour que tout retrait donne `remove`.
4. **Ajouter une catégorie « faits utilisateur »**, bornée séparément, pour couvrir `fact_recall`.
5. **Réduire le coût** : ne déclencher la maintenance que pour les messages susceptibles de contenir une instruction (filtre peu coûteux), ou raccourcir le prompt de maintenance.
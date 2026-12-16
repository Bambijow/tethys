# RFC-003 : `tethys-scene` & `tethys-mcp` — Format JSON Canonique, Isolation d'Essaim & Protocole MCP

- **Statut :** Verrouillé (Accepté)
- **Issues GitHub :** [#7](https://github.com/Bambijow/tethys/issues/7), [#8](https://github.com/Bambijow/tethys/issues/8), [#14](https://github.com/Bambijow/tethys/issues/14), [#24](https://github.com/Bambijow/tethys/issues/24)
- **Crates :** `tethys-scene`, `tethys-mcp`
- **Références :** [RFC-000](./2026-12-16-rfc-000-architecture-1-0.md), [RFC-001](./2026-12-16-rfc-001-ecs-snapshots.md), [RFC-002](./2026-12-16-rfc-002-sim-and-luau.md)

---

## 1. Structure d'un Projet Tethys & Format JSON Canonique

### 1.1 Découpage en fichiers (zéro scène monolithique)
```text
my-indie-game/
├── project.toml                  # Seul fichier TOML : nom, profil 2D/HD-2D/3D, fixed_dt, entrées
├── schemas/
│   └── components.json           # Schéma JSON des composants gameplay custom (mappés en POD ECS)
├── prefabs/
│   ├── player.prefab.json
│   └── enemy_slime.prefab.json
├── scenes/
│   └── level_01/
│       ├── scene.json            # Métadonnées scène, caméra, environnement, liste des layers
│       └── layers/
│           ├── geometry.layer.json
│           ├── gameplay.layer.json
│           └── lighting.layer.json
├── ui/
│   └── hud.ui.json               # Arbre déclaratif taffy
├── scripts/
│   └── player_movement.luau      # Scripts Luau --!strict
├── shaders/
│   └── toon_water.slang          # Shaders Slang-Core optionnels
└── assets/                       # Sources brutes + manifestes générés par asset.ingest
```

### 1.2 Règles du JSON Canonique (optimisé LLM & Git)
1. **Validation stricte par JSON Schema Draft 2020-12** embarqué dans le binaire moteur (compatible *Constrained Decoding* des LLM).
2. **Identifiants stables obligatoires :** Chaque entité possède un `id` sémantique unique dans son scope (`"door_corridor_12"` ou `"slime_04_a9f2"`), jamais adressé par indice de tableau.
3. **Héritage de Prefabs & Omission des défauts :** Une instance de prefab ne sérialise **que ses overrides** par rapport au prefab parent (`"prefab": "prefabs/enemy_slime.prefab.json", "overrides": { "Transform3D": { "pos": [4.0, 0.0, -2.0] } }`).
4. **Formatage canonique déterministe sur disque :**
   * Clés d'objets triées alphabétiquement.
   * Vecteurs courts (`[x, y, z]`, `[r, g, b, a]`) maintenus sur une seule ligne.
   * Entités triées par `id` dans leur layer.
   * Résultat : diffs Git minimaux, zéro bruit de reformattage entre agents.

---

## 2. Transactions Sémantiques (`scene.patch`) & Merge 3-Way

Les agents IA ne réécrivent **jamais** un fichier de scène complet en texte brut ; ils soumettent des **patchs sémantiques atomiques** :

```json
{
  "base_rev": "rev_8f2a9c10",
  "scene": "scenes/level_01",
  "ops": [
    {
      "op": "update_component",
      "layer": "gameplay",
      "entity": "player_spawn",
      "component": "Transform3D",
      "fields": { "pos": [1.5, 2.0, 0.0] }
    },
    {
      "op": "spawn_entity",
      "layer": "gameplay",
      "entity": "door_14",
      "prefab": "prefabs/iron_door.prefab.json",
      "overrides": { "Transform3D": { "pos": [12.0, 0.0, 0.0] } }
    }
  ]
}
```

### Opérations supportées
* `spawn_entity`, `despawn_entity`, `add_component`, `remove_component`, `update_component`, `reparent_entity`, `update_prefab`, `update_ui_node`, `put_script`, `put_shader`.

### Algorithme de concurrence optimiste & Merge Sémantique 3-Way
* Chaque `ChangeSet` porte un `base_rev` (hash de la révision workspace de départ).
* À la promotion (`workspace.commit_changeset`), le serveur compare les champs mutés entre `base_rev → current_head` et `base_rev → incoming` à la granularité **`(file, entity_id, component_name, field_path)`** :
  * **Disjoints** (ex. Agent A modifie `door_14.Transform3D.pos`, Agent B modifie `door_14.Light.intensity` ou une autre entité) → **merge automatique sans conflit** + re-validation `critic.check`.
  * **Même champ muté différemment** → refus propre **`409 Conflict`** retournant uniquement la liste des champs en conflit (`{ path, base, head, incoming }`) pour que l'agent rebase sa session en 1 tour.

---

## 3. Architecture Concurrence d'Essaim (Swarm Isolation)

Le daemon `tethys-mcp` sépare strictement **l'exploration en RAM** de **l'état persistant** :

1. **Pool de `SimSession` en RAM (16 à 32 sessions simultanées) :**
   * Chaque agent obtient une session isolée via `session.fork(base_rev?)`.
   * Les assets lourds (meshes, textures, colliders statiques, manifestes) sont partagés en lecture seule via `Arc<AssetStore>`.
   * Les patchs (`scene.patch`, `script.put`) appliqués dans une session mutent uniquement un **overlay en mémoire** + le `SimWorld` privé de la session. **Aucune écriture disque** tant que l'agent expérimente.
2. **Promotion par ChangeSet validé (`changeset.propose`) :**
   * Un agent ne peut proposer son overlay à l'intégration que si `critic.check` passe (0 erreur) et que le rapport `critic.play` associé est joint.
   * Les ChangeSets proposés entrent dans la file de revue humaine du **Player / Reviewer** (`Approve / Diff / Revert`) ou peuvent être auto-mergés sur une branche de travail Git dédiée en mode CI/essaim supervisé.
3. **Exécution parallèle :** Un appel `critic.play` multi-seeds ou multi-scénarios dispatche automatiquement les runs sur le pool `rayon` (1 `SimWorld` mono-thread par cœur).

---

## 4. Catalogue Complet du Serveur MCP (`tethys-mcp`)

Transport supporté : **stdio** (local Claude Code / Cursor / Codex / Antigravity) et **Streamable HTTP / SSE** (essaims distants ou VPS headless, avec auth bearer token optionnelle pour le mode distant).

### 4.1 Gestion de session & Workspace
* `project.info()` : Retourne `project.toml`, profil, révision `head_rev`, liste des scènes, prefabs, scripts et budgets configurés.
* `session.fork({ base_rev?, scene })` → `{ session_id, base_rev }`
* `session.close({ session_id })`
* `changeset.propose({ session_id, summary, critic_report_id })` → `{ changeset_id, status: "pending_review" | "conflict", conflicts? }`

### 4.2 Inspection & Mutation de Scènes (Token-Efficient)
* `scene.query({ session_id, filter: { components?, layer?, name_glob?, bbox? }, fields?, limit? })` : Retourne une vue tabulaire compacte (jamais un dump géant).
* `scene.inspect({ session_id, entity })` : Retourne tous les composants et l'héritage prefab d'une entité.
* `scene.patch({ session_id, ops })` : Applique une transaction atomique en mémoire ; rollback automatique de la transaction si une op échoue à la validation schéma.
* `script.put({ session_id, path, source })` : Met à jour un script Luau en mémoire et déclenche le hot-reload (< 5 ms).
* `shader.put({ session_id, path, source })` : Met à jour un shader Slang-Core en mémoire et vérifie la compilation SPIR-V/WGSL.

### 4.3 Assets (cf. RFC-005)
* `asset.ingest({ paths, options? })` : Lance la quarantaine et retourne les handles + avertissements.
* `asset.manifest({ handle_or_path })` : Retourne la fiche sémantique JSON compacte (bbox en mètres, os, clips d'animation, matériaux, colliders).
* `asset.search({ kind?, tag?, query? })` : Liste compacte des assets disponibles.

### 4.4 QA, Télémétrie & Optique (cf. RFC-004)
* `critic.check({ session_id })` : Validation pré-vol < 15 ms (scène, références assets, types Luau `--!strict`, shaders Slang-Core).
* `critic.play({ session_id, scenario, seeds?, invariants, max_ticks })` : Playtest headless à vitesse CPU maximale, retourne pass/fail + résumés causaux compacts.
* `argus.diff_entity({ session_id, run_id, entity, tick_a, tick_b })` : Delta ciblé < 300 tokens.
* `argus.trace_input({ session_id, run_id, tick, action })` : Chaîne causale complète d'un input (UI / gardes gameplay / physique).
* `argus.diagnose_failure({ session_id, run_id, assertion_id })` : Diagnostic mathématique spatial (apogée, vecteur vitesse, distance signée au collider cible).
* `argus.screenshot({ session_id, run_id, tick, camera?, overlays? })` : Capture GPU offscreen (matériel ou Lavapipe) d'une unique frame + overlays Set-of-Mark / hitboxes / vecteurs.
* `argus.lighting_audit({ session_id, run_id, tick, camera? })` : Audit compute luminance/contraste/pixels brûlés sans coût tokens image.

---

## 5. Critères d'Acceptation

1. 16 clients MCP concurrents forkant la même scène, appliquant des `scene.patch` disjoints et lançant `critic.play` en parallèle s'exécutent sans corruption mémoire ni contention disque.
2. Le merge 3-way fusionne automatiquement 2 patchs modifiant deux composants distincts d'une même entité, et retourne un `409 Conflict` structuré lorsque le même champ est modifié de façon incompatible.
3. Tout JSON écrit sur disque passe la validation JSON Schema et est idempotent (ré-écrire une scène chargée produit un diff Git vide).
4. La consommation médiane d'un diagnostic complet (`critic.play` échoué + `argus.diff_entity` + `argus.trace_input`) reste **<= 600 tokens**.

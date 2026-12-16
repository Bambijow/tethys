# RFC-004 : `tethys-argus` — Open-Argus (Télémétrie Causale, Time-Travel & QA Autonome)

- **Statut :** Verrouillé (Accepté)
- **Issues GitHub :** [#5](https://github.com/Bambijow/tethys/issues/5), [#8](https://github.com/Bambijow/tethys/issues/8), [#12](https://github.com/Bambijow/tethys/issues/12), [#17](https://github.com/Bambijow/tethys/issues/17), [#21](https://github.com/Bambijow/tethys/issues/21), [#22](https://github.com/Bambijow/tethys/issues/22), [#23](https://github.com/Bambijow/tethys/issues/23)
- **Crate :** `tethys-argus` (Plan Simulation pur ; pont optique `argus.screenshot` & `argus.lighting_audit` invoqué paresseusement via `tethys-mcp` / `tethys-render`)
- **Références :** [RFC-000](./2026-12-16-rfc-000-architecture-1-0.md), [RFC-001](./2026-12-16-rfc-001-ecs-snapshots.md), [RFC-002](./2026-12-16-rfc-002-sim-and-luau.md), [RFC-006](./2026-12-16-rfc-006-presentation-render-audio-player.md)

---

## 1. Mission

**Open-Argus** est le moteur de diagnostic causal de Tethys. Il remplace le « deviner à l'aveugle » des LLM par des **preuves déterministes structurées en < 300–600 tokens**, et ne réveille le GPU offscreen que pour des captures chirurgicales ciblées.

---

## 2. `critic.check` — Validation Statique Pré-Vol (< 15 ms)

Exécuté avant tout playtest ou commit de ChangeSet. Retourne une liste d'erreurs structurées `{ code, severity, file, entity?, line?, message, hint }` :

1. **Validation Schéma Scène & Prefabs :** Vérification JSON Schema Draft 2020-12, résolution des cycles d'héritage de prefabs, unicité des IDs d'entités et validité des relations parent/enfant (zéro cycle).
2. **Intégrité des Références Assets :** Toute clé (`mesh`, `material`, `anim_clip`, `bone_socket`, `sound`) est vérifiée contre les manifestes produits par `tethys-assets` (RFC-005). Une faute de frappe sur un nom d'os ou d'animation échoue ici en < 1 ms.
3. **Typage & Pureté Luau :** Exécution de `luau-analyze --strict` + passe AST vérifiant l'absence d'état global mutable au niveau module (contrat stateless RFC-002) et la conformité des noms de composants au schéma `schemas/components.json`.
4. **Compilation à blanc Shaders (`Slang-Core`) :** Compilation Slang → SPIR-V + WGSL + validation des slots de bindings contre les matériaux déclarés (avec cache hashé par source).
5. **Checks Géométriques Pré-Vol (Anti-Pièges Raster Zero-Bake) :**
   * Avertissement/erreur si un mur occluder 3D est *single-sided* ou d'épaisseur < `0,08 m` (source classique de light leaks en GI probes/SDF).
   * Vérification qu'aucune entité spawnable ne pénètre un collider statique à $T = 0$.

---

## 3. Flight Recorder Hybride en RAM

Chaque `critic.play` (ou session live dans le Player) enregistre un flux circulaire en RAM :
* **Capacité configurable :** défaut `18_000` ticks (5 minutes à 60 Hz) dans un ring-buffer binaire pré-alloué (~32–64 Mo max par session).
* **Contenu par tick :**
  1. `TickInputFrame` (inputs bruts + actions résolues).
  2. `WorldDelta` (pages sales ECS 4 KiB issues de RFC-001).
  3. `CausalRing` : événements `InputTrace`, `GuardEval` (évaluations de `tethys.guard`), `CollisionEvent` et `ScriptError`.
* **Keyframes complets :** Capturés tous les $K = 60$ ticks (incluant état complet `rapier2d`/`rapier3d`).
* **Export Replay déterministe (`.tethys-replay`) :** Pour partager un bug ou le rejouer dans le Player, seuls le `base_rev`, la seed RNG et le flux `TickInputFrame` sont sérialisés sur disque (quelques Ko pour plusieurs minutes de gameplay).

---

## 4. `critic.play` — Playtest Headless par Contrat

Permet à un agent de lancer des scénarios déterministes à > 5 000 ticks/s sur $1..N$ seeds en parallèle :

### 4.1 Modes de pilotage de scénario
1. **Timeline d'inputs scriptée :** Séquence déterministe `[{ tick_start, tick_end, action, value }]` (ex. tester un saut pixel-perfect ou un combo).
2. **Bot de navigation / objectif :** Bot déterministe intégré s'appuyant sur le NavMesh/Grille 2D de `tethys-sim` pour tenter d'atteindre une cible, activer un trigger ou explorer une zone.
3. **Replay existant :** Rejoue un `.tethys-replay` enregistré par un humain ou un agent pour valider une non-régression.

### 4.2 Invariants programmables (Assertions)
* `reach_entity_or_zone { entity, target_zone, before_tick }`
* `stay_within_bounds { entity, aabb }` (détection de chute hors map / tunneling physique)
* `no_script_errors` & `no_fuel_exhausted`
* `component_predicate { entity, component, field, op, value, mode: "always" | "eventually" | "never" }`
* `determinism_check { rollback_every_n_ticks?: u32 }` (vérifie que le `state_hash()` reste identique avec rollbacks injectés)
* **Budgets déterministes (valides partout, y compris CI sans GPU) :**
  * `max_sim_tick_us` (médiane/P99 sur runner dédié ; avertissement seulement sur machine partagée)
  * `max_script_fuel_per_tick` (strictement déterministe)
  * `max_active_entities`, `max_dynamic_bodies`
  * **Budgets GPU architecturaux déterministes** (lorsque le pass graphique est interrogé) : `max_draw_calls`, `max_triangles`, `max_overdraw_ratio` (compteur stencil), `max_vram_estimate_mb`. *(Les timings matériels GPU en ms sont strictement isolés dans un profil `gpu_hardware_bench`, jamais mélangés aux assertions CI Lavapipe).*

---

## 5. Outils de Diagnostic Causal (Token Budget < 300 tokens/appel)

### 5.1 `argus.diff_entity(run_id, entity, tick_a, tick_b)`
Reconstruit l'état de `entity` à `tick_a` et `tick_b` en appliquant les `WorldDelta` depuis les keyframes, puis retourne **uniquement les champs modifiés** avec leurs deltas numériques (ex. `Transform3D.pos: [1.0, 0.0, 0.0] -> [4.2, -0.5, 0.0] (delta: [+3.2, -0.5, 0.0])`).

### 5.2 `argus.trace_input(run_id, tick, action)`
Retourne la chaîne causale complète du jeton d'input émis à `tick` :
```json
{
  "tick": 412,
  "action": "jump",
  "stages": [
    { "stage": "ui_taffy", "result": "pass_through", "top_hit": null },
    { "stage": "script_guard", "script": "player_movement.luau:48", "guard": "coyote_time", "passed": false, "metrics": { "elapsed_ms": 142.0, "max_ms": 100.0 } }
  ],
  "outcome": "blocked_by_guard"
}
```
Si l'UI a intercepté l'input : `{ "stage": "ui_taffy", "result": "consumed", "consumed_by": "PauseModal", "z_index": 100 }`.

### 5.3 `argus.diagnose_failure(run_id, assertion_id)`
Analyse automatiquement la fenêtre `[fail_tick - 120, fail_tick]` autour d'un échec spatial/gameplay et calcule en Rust pur :
* Pour un saut / mouvement manqué : tick de décollage, vecteur vitesse initiale, apogée `(tick, y_max)`, point d'approche minimale vers le collider cible et **distance signée exacte manquante** (`missing_horizontal_m`, `missing_vertical_m`) + normales de contact éventuelles.
* Pour une collision / tunneling : vitesse relative à l'impact, épaisseur du collider traversé, et dernier tick valide.

---

## 6. Capture Optique Chirurgicale & Audit de Luminance (1.0)

### 6.1 `argus.screenshot(run_id, tick, camera?, resolution?, overlays?)`
* Reconstruit le `SimSnapshot` exact du tick demandé, réveille un contexte `wgpu` offscreen (GPU matériel si présent, sinon rasterizer logiciel Vulkan **Lavapipe** en CI Linux) pour **une unique frame** (ou 2–4 frames de préchauffage si TSR/Motion Vectors sont demandés), encode en PNG/WebP et renvoie le chemin/image.
* **Overlays sémantiques injectables :**
  * `set_of_mark` : projection écran des bounding boxes + badges numérotés `[#14 door_14]` avec table de correspondance JSON `{ "14": "door_14" }` pour les modèles multimodaux.
  * `colliders` : wireframe des colliders 2D/3D (vert = statique, cyan = dynamique, jaune = trigger).
  * `velocities` & `navmesh` : vecteurs vélocité et graphe de navigation.
  * `debug_view` : `"final" | "albedo" | "normals" | "depth" | "motion_vectors" | "reactive_mask" | "overdraw" | "gi_probes"`.

### 6.2 `argus.lighting_audit(run_id, tick, camera?)`
* Exécute un **compute shader d'analyse d'image** directement sur le buffer HDR/LDR offscreen et retourne du JSON pur (**0 token image**) :
  * Histogramme de luminance (16 buckets log), luminance moyenne/médiane/P95.
  * `% pixels brûlés` (clippés > 0,99) et `% pixels bouchés` (< 0,02).
  * **Ratio de contraste local** (WCAG-like) entre la silhouette du joueur/entité focus et son arrière-plan immédiat (détecte immédiatement un personnage illisible sur un fond trop sombre ou trop proche en valeur).
  * Compte de pixels avec `overdraw > seuil` (via compteur stencil).

*(Note : `argus.audit_raster` par diff perceptuel FLIP contre un Path Tracer est explicitement différé en V1.5+ conformément à RFC-000).*

---

## 7. Critères d'Acceptation

1. `critic.check` valide une scène de 500 entités + 10 scripts Luau + 5 shaders Slang en **<= 15 ms**.
2. `critic.play` détecte un saut trop court dans le Vertical Slice 2D et `argus.diagnose_failure` rapporte la distance manquante exacte à `±0,01 m`.
3. `argus.screenshot` avec `overlays: ["set_of_mark", "colliders"]` fonctionne de façon reproductible en CI Linux sans GPU via **Lavapipe**.
4. `argus.lighting_audit` détecte une scène intentionnellement sous-exposée (> 80 % pixels bouchés) ou un joueur à contraste < 1,5:1 sans envoyer d'image au LLM.

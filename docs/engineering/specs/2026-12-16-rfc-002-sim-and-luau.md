# RFC-002 : `tethys-sim` & `tethys-script` — Simulation Déterministe & VM Luau Stateless

- **Statut :** Verrouillé (Accepté)
- **Issues GitHub :** [#4](https://github.com/Bambijow/tethys/issues/4), [#5](https://github.com/Bambijow/tethys/issues/5), [#6](https://github.com/Bambijow/tethys/issues/6), [#23](https://github.com/Bambijow/tethys/issues/23)
- **Crates :** `tethys-sim`, `tethys-script`
- **Références :** [RFC-000](./2026-12-16-rfc-000-architecture-1-0.md), [RFC-001](./2026-12-16-rfc-001-ecs-snapshots.md)

---

## 1. Boucle de Simulation (`FixedMain`)

La simulation avance uniquement par pas de temps fixes (`dt` configurable par projet : `1/60 s`, `1/120 s` ou `1/30 s`, stocké en rationnel `(num: u32, den: u32)` + `f32` dérivé). Aucun `std::time::Instant` n'est lisible depuis la simulation.

### Ordre canonique des phases d'un tick (strictement déterministe)
1. **`InputIngest`** : Injection du paquet d'inputs du tick courant (`TickInputFrame`), résolution des actions mappées et passage dans la couche UI `taffy` (enregistrement des traces causales `InputTrace`).
2. **`ScriptPrePhysics`** : Exécution des systèmes Luau (`phase = "pre_physics"`) par ordre déclaré dans le manifeste du projet.
3. **`AnimationTick`** : Avancement des horloges d'animation (squelettiques 3D + flipbooks 2D), émission des `AnimEvent` déterministes (ex. `hitbox_open`, `footstep`) dans `EventQueue`.
4. **`NavigationStep`** : Mise à jour des agents de pathfinding (NavMesh 3D / Grille 2D) et écriture des vecteurs de steering souhaités.
5. **`PhysicsStep`** : Synchronisation ECS → Rapier, un pas fixe `rapier2d` ou `rapier3d`, synchronisation Rapier → ECS, émission des `CollisionEvent` triés par `(entity_a, entity_b)`.
6. **`ScriptPostPhysics`** : Exécution des systèmes Luau (`phase = "post_physics"`) réagissant aux collisions, événements d'animation et gardes gameplay.
7. **`UiLayoutResolve`** : Recalcul incrémental du layout `taffy` si l'arbre UI a été muté (garantissant des hitboxes UI exactes même en headless).
8. **`TransformPropagate`** : Calcul topologique déterministe des matrices monde (`GlobalTransform3D`) à partir de la hiérarchie parent/enfant (triée par profondeur puis `EntityId`).
9. **`SnapshotAndEmit`** : Émission des `AudioCmd` (taggées `(tick, entity, event_id)`), capture du `WorldDelta` (et `WorldKeyframe` tous les $K$ ticks) dans `tethys-argus`, et incrément du compteur `tick`.

---

## 2. Espace 3D Unifié & Double Backend Physique

### 2.1 Composants spatiaux unifiés
* `Transform3D` (POD, 40 octets) : `pos: [f32; 3]`, `rot: [f32; 4]` (quaternion unitaire), `scale: [f32; 3]`.
* `WorldProfile` (ressource projet) : `Pure2D | Side25D | Hd2D | Full3D`.
  * En `Pure2D` / `Side25D` / `Hd2D`, la physique utilise **`rapier2d`** sur le plan `(X, Y)` (ou `(X, Z)` en top-down diorama, configurable par `PhysicsPlane`), tandis que la 3e coordonnée (`Z` ou `Y` visuel / profondeur de tri) reste préservée dans `Transform3D` pour le rendu 3D unifié et les ombres.
  * En `Full3D`, la physique utilise **`rapier3d`**.

### 2.2 Intégration Rapier déterministe & snapshots
* Compilation avec `enhanced-determinism`.
* **Séparation Statique / Dynamique :** Les colliders de décor marqués `static: true` sont construits une fois au chargement de scène dans une structure immuable partagée (`StaticColliderSet`) et **exclus des snapshots par tick**.
* **Snapshot physique (Keyframes & Rollback) :** Pool de `PhysicsState` pré-alloués dans un buffer binaire plat (`rkyv` / sérialisation in-place) incluant impérativement `RigidBodySet`, `ColliderSet` (dynamiques), `ImpulseJointSet`, `IslandManager`, `BroadPhase` et `NarrowPhase` (caches de warm-starting) pour garantir zéro divergence post-rollback.
* **Character Controller déterministe intégré :** Contrôleur cinématique dédié 2D (pentes, *one-way platforms*, *coyote time*, *jump buffer*, pas d'accrochage sur jointures de tiles) et 3D (step-height, snap-to-ground) instrumenté nativement pour `open-argus`.

---

## 3. Systèmes Indés Intégrés dans `tethys-sim`

### 3.1 Animation & Événements Déterministes
* Les clips d'animation (flipbooks 2D issus de `.aseprite` et pistes squelettiques issues de `.glb`) sont des assets immuables (`Arc<AnimClip>`).
* `tethys-sim` stocke uniquement l'état POD (`AnimPlayer { clip_handle: u32, time_ticks: u32, speed: f32, flags: u32 }`) et évalue les pistes d'événements et os racines/hitboxes en mode headless.
* Le calcul complet des matrices de skinning de tous les os (pour le rendu GPU) est délégué au Plan Présentation à partir du `SimSnapshot` (sauf pour les os explicitement taggés `sim_socket: true`, ex. arme/main pour hitbox, évalués dans `tethys-sim`).

### 3.2 Navigation & Pathfinding Déterministe
* **2D / HD-2D :** Grille de navigabilité déterministe + A* / Jump Point Search (file de priorité à départage déterministe par `(f_cost, h_cost, node_id)`).
* **3D :** NavMesh statique pré-calculé à partir de la géométrie de collision statique (`recast`-like / triangulation navmesh déterministe) + A* + funnel smoothing déterministe.
* Exposé aux scripts Luau **et** aux bots de playtest de `critic.play`.

### 3.3 UI / HUD Déclaratif (`taffy`)
* L'arbre UI du jeu est décrit en JSON canonique (`ui/*.ui.json`) et résolu dans `tethys-sim` via **`taffy`** (Flexbox & CSS Grid, pure Rust, 0 dépendance GPU).
* Les rectangles calculés (`UiRect { x, y, w, h, z_index }`) servent simultanément :
  1. Au hit-testing et à la capture d'inputs/focus clavier-manette dans `tethys-sim` (produisant les traces exactes `ConsumedBy: PauseModal, z_index=100` même en headless).
  2. À la soumission des quads/textes dans `tethys-render`.

---

## 4. VM Gameplay « Zero-Cargo » : `tethys-script` (Luau `--!strict` Stateless)

### 4.1 Choix & Isolation
* Moteur : **Luau** embarqué via `mlua` (feature `luau`, mode sandbox activé).
* **Typage obligatoire :** Tous les scripts gameplay doivent commencer par `--!strict`. `critic.check` exécute l'analyseur statique Luau (`luau-analyze`) et rejette toute erreur de type ou variable globale non déclarée en **< 10 ms**.
* **Coupe-circuit déterministe (Fuel Metering) :** Hook d'interruption Luau comptant les instructions VM exécutées par système/tick. Dépassement du budget (défaut : `500_000` instructions/tick/système) → arrêt immédiat + erreur structurée `ScriptFuelExhausted { script, line, budget }` remontée dans `open-argus`.
* **Zéro API non déterministe :** Suppression de `os.clock`, `os.time`, `math.random`, `io`, `debug` non-sûrs. Les appels aléatoires passent exclusivement par `tethys.rng:next_f32()` (branché sur `ChaCha8Rng` du `World`).

### 4.2 Contrat « Stateless Scripts / ECS-Owned State »
* Pour éliminer le besoin de snapshotter la heap GC de Luau lors des rollbacks :
  * Les modules Luau sont **gelés** (`table.freeze`) après chargement ; aucune variable `local` mutable au niveau module n'est autorisée (vérifié statiquement par `critic.check` + verrouillage runtime des tables exportées).
  * Tout état gameplay personnalisé est déclaré dans un schéma JSON de composants (`schemas/components.json`), alloué comme composant POD typé dans `tethys-ecs` (`ComponentId >= 1024`), et lu/écrit via l'API `tethys`.
* **Conséquence :** Le hot-reload d'un script Luau (< 5 ms) remplace uniquement le bytecode des fonctions de systèmes sans perdre l'état courant du monde.

### 4.3 API Batch (Anti-Goulot FFI)
Pour tenir > 5 000 ticks/s, les interactions Luau ↔ ECS évitent les appels FFI unitaires par champ :
* **Requêtes structurées :** `world:query({ "Transform3D", "PlayerState" }, fn)` fournit des vues structurées ou des buffers plats par lots.
* **CommandBuffer différé :** `cmd:spawn(prefab, overrides)`, `cmd:despawn(entity)`, `cmd:emit_audio(sound_id, pos)`, `cmd:guard(name, condition, metrics)` enregistrent des commandes appliquées en batch à la fin de la phase système.
* **Instrumentation des gardes gameplay :** L'appel natif `tethys.guard("coyote_time", elapsed <= max, { elapsed = elapsed, max = max })` alimente directement le traceur causal de `tethys-argus` sans surcoût notable (désactivable en build release).

---

## 5. Critères d'Acceptation

1. Un jeu benchmark avec 500 entités pilotées par 5 systèmes Luau `--!strict` + physique Rapier tient **>= 5 000 ticks/s** sur 1 cœur CPU.
2. Une boucle infinie (`while true do end`) dans un script Luau est stoppée en **< 2 ms** avec `ScriptFuelExhausted` sans bloquer le daemon MCP.
3. Un hot-reload de script Luau modifiant la vitesse de saut s'applique en **< 5 ms** sur une `SimSession` active et passe `critic.check`.
4. Un clic sur un bouton de `PauseModal` en mode headless sans GPU retourne exactement la trace `ConsumedBy: PauseModal` via `taffy`.

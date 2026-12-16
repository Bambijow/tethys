# Tethys 1.0 — Plan de Découpage Séquentiel en Tickets Actionnables

- **Statut :** Publié sur GitHub (`Bambijow/tethys`, jalons M1–M4, issues `#1` → `#30`)
- **Specs sources :** [RFC-000](../specs/2026-12-16-rfc-000-architecture-1-0.md) à [RFC-007](../specs/2026-12-16-rfc-007-netcode-and-export.md)
- **Stratégie d'exécution :** 4 jalons séquentiels (**M1/V0.1 → M2/V0.2 → M3/V0.3 → M4/V1.0**). Au sein de chaque jalon, les tickets sans dépendance croisée peuvent être exécutés en parallèle par des workers isolés.

---

## Vue d'ensemble des Jalons

| Jalon | Nom | Tickets | Exit Gate (Preuve de sortie) |
| :--- | :--- | :---: | :--- |
| **M1 (V0.1)** | **Deterministic Brain** *(Headless pur + MCP)* | `T-01` → `T-08` | Un agent IA externe construit et débugge un mini-jeu 100 % headless via MCP à **>= 5 000 ticks/s**, snapshot **<= 0,2 ms**, replay bit-à-bit vérifié. |
| **M2 (V0.2)** | **Eyes & Hands** *(Rendu wgpu + Assets + Player)* | `T-09` → `T-16` | Premier Vertical Slice **2D/HD-2D** et **3D de base** jouables dans `tethys-player` (< 1 s boot, Time-Travel, Approve/Diff/Revert) + `argus.screenshot` Lavapipe CI. |
| **M3 (V0.3)** | **Zero-Bake Indie & Swarm** *(Qualité visuelle & essaim)* | `T-17` → `T-24` | Shaders Slang-Core, Radiance Cascades 2D, SDSM, GI 3D SDF/Probes, Prepass+MV+ReactiveMask+TSR MIT, Tilt-Shift HD-2D, `argus.lighting_audit`, Animation/NavMesh, Swarm 3-way merge. |
| **M4 (V1.0)** | **Multiplayer, Exports & Vertical Slices 1.0** | `T-25` → `T-30` | Rollback 2–8j + Prediction 16–64j (QUIC/WebTransport), `tethys export` (Linux/Win/WebGPU), et livraison des **Vertical Slices A (HD-2D) & B (3D)** co-produits par essaim d'agents. |

---

## Jalon M1 (V0.1) — Deterministic Brain *(Headless pur)*

### `T-01` — Bootstrap Workspace Cargo, `tethys-core` & Garde-Fous CI ([#1](https://github.com/Bambijow/tethys/issues/1))
- **Source spec :** [RFC-000](../specs/2026-12-16-rfc-000-architecture-1-0.md)
- **Dépendances :** Aucune
- **Crates / Chemins :** `Cargo.toml`, `crates/tethys-core/`, `.github/workflows/ci.yml`, `clippy.toml`, `deny.toml`
- **Livrables :** Workspace Rust Edition 2024, doubles licences `LICENSE-MIT` / `LICENSE-APACHE`, `tethys-core` (`Handle<T>`, `FixedTick`, `SimRng` sur `ChaCha8Rng`, `StateHash` BLAKE3, erreurs structurées), `clippy::disallowed_types` interdisant `HashMap`/`HashSet` dans le Plan Simulation, check CI de séparation hermétique Simulation vs Présentation.
- **Acceptation :** `cargo check --workspace`, `cargo clippy`, `cargo deny check` et le script de vérification de graphe de dépendances passent en CI.

### `T-02` — `tethys-ecs` : Stockage Paginé 4 KiB, Allocateur `EntityId` & Dirty-Tracking ([#2](https://github.com/Bambijow/tethys/issues/2))
- **Source spec :** [RFC-001](../specs/2026-12-16-rfc-001-ecs-snapshots.md)
- **Dépendances :** `T-01`
- **Crates / Chemins :** `crates/tethys-ecs/`
- **Livrables :** `EntityId { index, generation }`, allocateur FIFO déterministe, `ComponentRegistry` à `ComponentId(u16)` (zéro `TypeId`), `PagedBuffer` 4 KiB + `BitVec` de pages sales, `Query` déterministes, `SimResource`, `EventQueue<T: Pod>`.
- **Acceptation :** Tests unitaires complets + passage **Miri** sans UB sur toutes les structures paginées.

### `T-03` — `tethys-ecs` : Snapshots (`WorldDelta` / `WorldKeyframe`), Restore & `state_hash()` ([#3](https://github.com/Bambijow/tethys/issues/3))
- **Source spec :** [RFC-001](../specs/2026-12-16-rfc-001-ecs-snapshots.md)
- **Dépendances :** `T-02`
- **Crates / Chemins :** `crates/tethys-ecs/`
- **Livrables :** `capture_delta()`, `capture_keyframe()`, `restore_keyframe()`, `apply_delta()`, `world.state_hash()` BLAKE3, benchmarks Criterion (`cargo bench -p tethys-ecs`).
- **Acceptation :** **P99 `capture_delta()` <= 0,20 ms** avec 0 allocation heap sur 5 000 entités (20 % mutées) ; 32 `World` en parallèle sur `rayon` produisent 32 hash identiques.

### `T-04` — `tethys-sim` : Boucle `FixedMain`, `Transform3D` & Double Physique `rapier2d`/`rapier3d` ([#4](https://github.com/Bambijow/tethys/issues/4))
- **Source spec :** [RFC-002](../specs/2026-12-16-rfc-002-sim-and-luau.md)
- **Dépendances :** `T-03`
- **Crates / Chemins :** `crates/tethys-sim/`
- **Livrables :** Schedule linéaire strict `FixedMain`, propagation hiérarchique `GlobalTransform3D`, façade physique unifiée (`rapier2d` + `rapier3d` avec `enhanced-determinism`), séparation `StaticColliderSet` / corps dynamiques, snapshots Rapier pré-alloués (avec warm-starting), Character Controller cinématique 2D/3D (pentes, *one-way platforms*, *coyote time*).
- **Acceptation :** Benchmark headless >= 5 000 ticks/s ; 1 000 ticks avec 50 rollbacks produisent un `state_hash()` bit-à-bit identique à un run continu (2D et 3D).

### `T-05` — `tethys-sim` : Couche UI Déterministe `taffy` & Traçage Causal des Inputs ([#5](https://github.com/Bambijow/tethys/issues/5))
- **Source spec :** [RFC-002](../specs/2026-12-16-rfc-002-sim-and-luau.md), [RFC-004](../specs/2026-12-16-rfc-004-open-argus.md)
- **Dépendances :** `T-04`
- **Crates / Chemins :** `crates/tethys-sim/`
- **Livrables :** Arbre UI JSON résolu par `taffy` dans `UiLayoutResolve`, hit-testing et routage focus clavier/manette déterministe, émission des `InputTrace` (`ConsumedBy` vs `PassThrough`).
- **Acceptation :** Un test headless valide qu'un input intercepté par une modale UI `z_index=100` produit exactement `ConsumedBy: PauseModal, z_index=100` sans aucun GPU.

### `T-06` — `tethys-script` : VM Luau `--!strict` Stateless, Fuel Metering & API Batch ([#6](https://github.com/Bambijow/tethys/issues/6))
- **Source spec :** [RFC-002](../specs/2026-12-16-rfc-002-sim-and-luau.md)
- **Dépendances :** `T-04`
- **Crates / Chemins :** `crates/tethys-script/`
- **Livrables :** Intégration `mlua` (Luau sandboxé), purge des APIs non déterministes, analyse statique `luau-analyze --strict` + check AST stateless (zéro mutable module-level), mapping `schemas/components.json` → `ComponentId >= 1024`, fuel metering par hook d'interruption, API batch `world:query` + `CommandBuffer` + `tethys.guard(...)`, hot-reload < 5 ms.
- **Acceptation :** Boucle infinie coupée en < 2 ms (`ScriptFuelExhausted`) ; hot-reload <= 5 ms ; 500 entités pilotées par Luau + Rapier >= 5 000 ticks/s.

### `T-07` — `tethys-scene` : Format JSON Canonique, JSON Schema, Prefabs/Layers & `scene.patch` ([#7](https://github.com/Bambijow/tethys/issues/7))
- **Source spec :** [RFC-003](../specs/2026-12-16-rfc-003-scene-and-mcp.md)
- **Dépendances :** `T-04`, `T-06`
- **Crates / Chemins :** `crates/tethys-scene/`
- **Livrables :** Loader `project.toml`, JSON Schema Draft 2020-12 embarqués, résolution d'héritage de Prefabs & Layers, sérialiseur JSON canonique déterministe, moteur transactionnel `scene.patch` avec rollback atomique sur erreur.
- **Acceptation :** Round-trip load → canonical save produit un diff vide ; patch invalide n'altère aucun octet de l'état mémoire.

### `T-08` — `tethys-argus` v0 & `tethys-mcp` v0 : Flight Recorder, `critic.check`/`critic.play` & Serveur MCP Headless ([#8](https://github.com/Bambijow/tethys/issues/8))
- **Source spec :** [RFC-003](../specs/2026-12-16-rfc-003-scene-and-mcp.md), [RFC-004](../specs/2026-12-16-rfc-004-open-argus.md)
- **Dépendances :** `T-05`, `T-06`, `T-07`
- **Crates / Chemins :** `crates/tethys-argus/`, `crates/tethys-mcp/`, `crates/tethys-cli/`
- **Livrables :** Flight Recorder hybride (ring-buffer RAM + `.tethys-replay`), `critic.check` (< 15 ms), `critic.play` (inputs scriptés + invariants + multi-seeds `rayon`), `argus.diff_entity`, `argus.trace_input`, `argus.diagnose_failure` (calcul spatial apogée / distance manquante), serveur MCP stdio + HTTP/SSE avec pool de 16 `SimSession` CoW, commande `tethys mcp`.
- **Acceptation (Exit Gate M1) :** Un test end-to-end MCP (simulant un agent) crée une scène, injecte un script Luau avec un saut trop court, diagnostique la distance manquante en < 600 tokens, patche le script et passe `critic.play` au vert à >= 5 000 ticks/s.

---

## Jalon M2 (V0.2) — Eyes & Hands *(Rendu `wgpu` + Assets + Player)*

### `T-09` — `tethys-assets` : Quarantaine `asset.ingest`, Cache BLAKE3 & Manifeste JSON ([#9](https://github.com/Bambijow/tethys/issues/9))
- **Source spec :** [RFC-005](../specs/2026-12-16-rfc-005-asset-ingest.md)
- **Dépendances :** `T-07`
- **Crates / Chemins :** `crates/tethys-assets/`
- **Livrables :** Pipeline d'ingestion `.glb`/`.gltf` (`meshoptimizer` LODs, MikkTSpace, colliders `trimesh_static` / `convex_hull` / `compound_vhacd` / `primitive_fit`, extraction squelette & animations), `.aseprite` (atlas + flipbooks + calques normal/emissive), `.png`/`.ktx2` (BasisU), `.ogg`/`.wav`, cache content-addressed BLAKE3, génération `*.manifest.json` + warnings automatiques, intégration `critic.check` (vérif références assets/os/clips).
- **Acceptation :** 20 assets de tests ingérés + 100 % cache hit < 5 ms au second passage ; porte ouverte dans un `.glb` `trimesh_static` reste traversable dans `critic.play`.

### `T-10` — `tethys-render` : Contrat `PresentationFrame`, Trait RHI Fin & Render-Graph sur `wgpu` ([#10](https://github.com/Bambijow/tethys/issues/10))
- **Source spec :** [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md)
- **Dépendances :** `T-04`, `T-09`
- **Crates / Chemins :** `crates/tethys-render/`
- **Livrables :** Extraction `PresentationFrame` interpolé (lecture seule), Render-Graph déclaratif (déclaration passes, aliasing ressources transitoires, barrières), backend `wgpu` (fenêtré + offscreen headless GPU/Lavapipe), traits hooks Tier-1 (`TemporalUpscaler`, `LightingBackend`), compteurs architecturaux déterministes (draw calls, triangles, VRAM estimée).
- **Acceptation :** Frame offscreen rendue proprement sur GPU matériel et sur **Lavapipe** en CI Linux sans écran.

### `T-11` — `tethys-render` : Pipeline Unifié Base 2D/HD-2D & 3D (Clustered Forward+ v1) ([#11](https://github.com/Bambijow/tethys/issues/11))
- **Source spec :** [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md)
- **Dépendances :** `T-10`
- **Crates / Chemins :** `crates/tethys-render/`
- **Livrables :** Caméras ortho *pixel-perfect* (sub-pixel snapping) & perspective, rendu meshes 3D PBR/Toon + skinning GPU basique, rendu Sprite-Cards 2D/HD-2D avec normal/emissive maps et projection d'ombres 3D, Light Culling Clustered compute, ombres directionnelles cascades de base, rendu UI `taffy` + texte MSDF (`glyphon`).
- **Acceptation :** Rendu simultané dans une même scène d'un sol 3D PBR, d'un mesh toon, d'un sprite-card normal-mappé qui projette une ombre et d'un HUD `taffy` lisible.

### `T-12` — `tethys-render` + `tethys-mcp` : `argus.screenshot` Offscreen & Overlays Set-of-Mark ([#12](https://github.com/Bambijow/tethys/issues/12))
- **Source spec :** [RFC-004](../specs/2026-12-16-rfc-004-open-argus.md), [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md)
- **Dépendances :** `T-08`, `T-11`
- **Crates / Chemins :** `crates/tethys-render/`, `crates/tethys-mcp/`
- **Livrables :** Réveil paresseux du contexte `wgpu` offscreen pour 1 frame d'un replay `run_id` à un `tick` exact, rendu des overlays (`set_of_mark` + table JSON d'IDs, wireframes colliders, vecteurs vélocité, vues `albedo`/`normals`/`depth`), outil MCP `argus.screenshot`.
- **Acceptation :** `argus.screenshot` génère un PNG avec badges `[#14 door_14]` en CI Linux via Lavapipe sans bloquer les runs headless.

### `T-13` — `tethys-audio` : Audio Événementiel Rollback-Safe (`kira`) ([#13](https://github.com/Bambijow/tethys/issues/13))
- **Source spec :** [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md)
- **Dépendances :** `T-04`, `T-09`
- **Crates / Chemins :** `crates/tethys-audio/`
- **Livrables :** Consommateur `AudioCmd`, intégration `kira` (Linux/Windows/WebAudio), spatialisation 2D/3D, bus (`master`/`sfx`/`music`/`ui`), registre de déduplication `(tick, entity_id, event_id)` sur 128 ticks + fade-out 15 ms sur annulation rollback.
- **Acceptation :** Test automatisé vérifiant qu'un rollback de 8 ticks ne rejoue jamais deux fois un son d'impact et coupe un son prédit à tort.

### `T-14` — `tethys-player` : Player / Reviewer Natif (`egui` sur `wgpu`, < 1 s) ([#14](https://github.com/Bambijow/tethys/issues/14))
- **Source spec :** [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md), [RFC-003](../specs/2026-12-16-rfc-003-scene-and-mcp.md)
- **Dépendances :** `T-08`, `T-11`, `T-13`
- **Crates / Chemins :** `crates/tethys-player/`, `crates/tethys-cli/`
- **Livrables :** Fenêtre native `winit` + `wgpu` + overlay `egui`, démarrage < 1 000 ms, contrôle joueur live, barre Time-Travel branchée zéro-copie sur le Flight Recorder (`Pause`, `Step ±1`, `Scrub`, `Take Control`), toggles overlays debug, panneau de revue `Approve / Diff / Revert` des ChangeSets MCP, commande `tethys play`.
- **Acceptation :** Cold boot <= 1 000 ms ; scrubbing instantané sur 3 000 ticks ; clic `Approve` écrit le ChangeSet proprement et `Revert` restaure l'état antérieur.

### `T-15` — Proto Vertical Slice A (2D/HD-2D) piloté par Agent MCP ([#15](https://github.com/Bambijow/tethys/issues/15))
- **Source spec :** [RFC-000](../specs/2026-12-16-rfc-000-architecture-1-0.md)
- **Dépendances :** `T-12`, `T-14`
- **Crates / Chemins :** `examples/slice-hd2d/`
- **Livrables :** Scène diorama 2D/HD-2D de base (mouvement, saut, plateformes, sprite animé, HUD vie, audio) assemblée via MCP avec suite `critic.play` et screenshots Lavapipe CI.
- **Acceptation :** Jouable dans `tethys-player` + 100 % vert dans `critic.play` en CI.

### `T-16` — Proto Vertical Slice B (3D Stylisé) piloté par Agent MCP ([#16](https://github.com/Bambijow/tethys/issues/16))
- **Source spec :** [RFC-000](../specs/2026-12-16-rfc-000-architecture-1-0.md)
- **Dépendances :** `T-12`, `T-14`
- **Crates / Chemins :** `examples/slice-3d/`
- **Livrables :** Arène 3D simple avec personnage `.glb`, caméra TPS/Top-Down, physique `rapier3d`, HUD et suite `critic.play`.
- **Acceptation (Exit Gate M2) :** Les deux slices (A & B) sont jouables dans `tethys-player` et validées en CI.

---

## Jalon M3 (V0.3) — Zero-Bake Indie Quality & Swarm

### `T-17` — Pipeline Shader Slang (`Slang-Core` → SPIR-V / WGSL) & Validation `critic.check` ([#17](https://github.com/Bambijow/tethys/issues/17))
- **Source spec :** [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md), [RFC-004](../specs/2026-12-16-rfc-004-open-argus.md)
- **Dépendances :** `T-11`
- **Crates / Chemins :** `crates/tethys-render/`, `crates/tethys-mcp/`
- **Livrables :** Compilateur Slang isolé côté dev/build (profil strict `Slang-Core` vérifiant la portabilité SPIR-V + WGSL), extraction réflexion JSON des bindings, hot-reload shader via MCP `shader.put`, validation dans `critic.check`.
- **Acceptation :** Un shader custom Slang compile vers SPIR-V **et** WGSL en < 15 ms (avec cache) et échoue proprement avec numéro de ligne si une feature non-WebGPU est utilisée.

### `T-18` — Prepass (Depth + Normals + Motion Vectors 3D + Reactive Mask) & TSR Maison 100 % MIT ([#18](https://github.com/Bambijow/tethys/issues/18))
- **Source spec :** [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md)
- **Dépendances :** `T-17`
- **Crates / Chemins :** `crates/tethys-render/`
- **Livrables :** Prepass complet, séquence de jitter Halton, marquage automatique `Reactive Mask = 1.0` sur changement de frame flipbook / VFX, filtrage analytique *pixel-art anti-aliased* en UV pour sprites HD-2D, implémentation compute shaders du **TSR maison MIT** derrière `TemporalUpscaler`, vues debug `motion_vectors` et `reactive_mask`.
- **Acceptation :** Zéro ghosting sur flipbook HD-2D animé sous TSR MIT ; gain net de perf à résolution interne 70 % → 1080p.

### `T-19` — Ombres Auto-Calibrées (SDSM) & Tilt-Shift Bokeh DoF (HD-2D) ([#19](https://github.com/Bambijow/tethys/issues/19))
- **Source spec :** [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md)
- **Dépendances :** `T-18`
- **Crates / Chemins :** `crates/tethys-render/`
- **Livrables :** Compute min/max depth réduction par frame pour resserrement automatique des cascades d'ombres (SDSM), calcul automatique du *normal-offset bias*, passe **Tilt-Shift Bokeh DoF** physique pour le profil `Hd2D`, tonemapping AgX + Bloom.
- **Acceptation :** Aucun réglage manuel de shadow bias requis dans le JSON de scène ; zéro shadow acne / peter-panning sur les deux Vertical Slices.

### `T-20` — Illumination Globale Zero-Bake 2D/HD-2D : Radiance Cascades Compute ([#20](https://github.com/Bambijow/tethys/issues/20))
- **Source spec :** [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md)
- **Dépendances :** `T-17`
- **Crates / Chemins :** `crates/tethys-render/`
- **Livrables :** Passe compute **Radiance Cascades 2D** compatible `wgpu` (SPIR-V & WGSL), support occluders + surfaces émissives + normales 2D/HD-2D, intégration dans le profil `web_lite` et `indie_standard`.
- **Acceptation :** < 1,0 ms en 1080p sur GPU milieu de gamme ; ombres douces et lumière globale dynamiques sans baking sur le Vertical Slice A.

### `T-21` — Illumination Globale Zero-Bake 3D : SDF par Maillage & Sondes Guidées par Rapier ([#21](https://github.com/Bambijow/tethys/issues/21))
- **Source spec :** [RFC-005](../specs/2026-12-16-rfc-005-asset-ingest.md), [RFC-006](../specs/2026-12-16-rfc-006-presentation-render-audio-player.md)
- **Dépendances :** `T-09`, `T-19`
- **Crates / Chemins :** `crates/tethys-assets/`, `crates/tethys-render/`
- **Livrables :** Génération de volume SDF local par maillage dans `asset.ingest` (`*.tsdf`, mode asynchrone sur `fast_preview`), placement automatique d'une grille dynamique de sondes d'irradiance/réflexion guidée par la topologie `StaticColliderSet` Rapier (évitement des murs), évaluation GI 3D dynamique Zero-Bake + vue debug `gi_probes`, check géométrique pré-vol des murs *single-sided* / minces dans `critic.check`.
- **Acceptation :** Zéro sonde coincée dans un mur sur une scène 3D à couloirs ; rebond indirect dynamique sans lightmap sur le Vertical Slice B.

### `T-22` — `argus.lighting_audit` & Budgets GPU Architecturaux (Overdraw Stencil) ([#22](https://github.com/Bambijow/tethys/issues/22))
- **Source spec :** [RFC-004](../specs/2026-12-16-rfc-004-open-argus.md)
- **Dépendances :** `T-18`, `T-20`, `T-21`
- **Crates / Chemins :** `crates/tethys-render/`, `crates/tethys-argus/`, `crates/tethys-mcp/`
- **Livrables :** Compute shader d'analyse luminance/contraste local autour de l'entité focus (`argus.lighting_audit`, sortie JSON pur), compteur d'overdraw par stencil + heatmap debug, intégration des budgets architecturaux (`max_draw_calls`, `max_triangles`, `max_overdraw_ratio`, `max_vram_estimate_mb`) dans `critic.play`.
- **Acceptation :** `argus.lighting_audit` détecte une scène bouchée et un personnage à faible contraste en 0 token image, y compris sous Lavapipe CI.

### `T-23` — Animation Déterministe (`AnimPlayer` + Sockets) & Navigation (NavMesh 3D / Grille 2D) dans `tethys-sim` ([#23](https://github.com/Bambijow/tethys/issues/23))
- **Source spec :** [RFC-002](../specs/2026-12-16-rfc-002-sim-and-luau.md), [RFC-004](../specs/2026-12-16-rfc-004-open-argus.md)
- **Dépendances :** `T-04`, `T-09`
- **Crates / Chemins :** `crates/tethys-sim/`, `crates/tethys-argus/`
- **Livrables :** Composant POD `AnimPlayer`, émission déterministe des `AnimEvent` (`hitbox_open`) et évaluation headless des os `sim_socket: true`, générateur déterministe Grille 2D + NavMesh 3D depuis `StaticColliderSet`, pathfinding A* déterministe exposé à Luau et aux **bots de navigation autonomes** de `critic.play`.
- **Acceptation :** Un bot `critic.play` navigue de façon 100 % reproductible dans un labyrinthe 2D et une arène 3D avec obstacles ; une hitbox dépendante d'un `AnimEvent` fonctionne en headless pur.

### `T-24` — Swarm Isolation Complète : Merge Sémantique 3-Way & Gestion Multi-Agents MCP ([#24](https://github.com/Bambijow/tethys/issues/24))
- **Source spec :** [RFC-003](../specs/2026-12-16-rfc-003-scene-and-mcp.md)
- **Dépendances :** `T-08`, `T-14`
- **Crates / Chemins :** `crates/tethys-scene/`, `crates/tethys-mcp/`, `crates/tethys-player/`
- **Livrables :** Merge sémantique 3-way au niveau `(file, entity_id, component, field_path)`, gestion `base_rev` / `409 Conflict` structuré, file de ChangeSets multi-agents dans `tethys-player` avec diff visuel sémantique, support 32 `SimSession` simultanées.
- **Acceptation (Exit Gate M3) :** 8 clients MCP concurrents modifient des couches/composants en parallèle : 100 % des patchs disjoints fusionnent sans conflit, les conflits champ-à-champ retournent un `409` exploitable en 1 tour.

---

## Jalon M4 (V1.0) — Multiplayer, Exports Standalone & Livraison 1.0

### `T-25` — `tethys-net` : Transport QUIC / WebTransport, Simulateur Réseau Headless & Relais `tethys-relay` ([#25](https://github.com/Bambijow/tethys/issues/25))
- **Source spec :** [RFC-007](../specs/2026-12-16-rfc-007-netcode-and-export.md)
- **Dépendances :** `T-04`, `T-08`
- **Crates / Chemins :** `crates/tethys-net/`, `crates/tethys-relay/`
- **Livrables :** Abstraction transport datagrams + streams fiables (`quinn` natif + WebTransport `wasm32`), simulateur réseau déterministe en mémoire (RTT, jitter, perte %, réordonnancement) branché sur `critic.play`, binaire relais léger `tethys-relay`.
- **Acceptation :** Tests unitaires de transport natif + simulation perte 5 % déterministe en CI.

### `T-26` — `tethys-net` : Rollback Netcode (2–8j) avec Checksum BLAKE3 & Resync Automatique ([#26](https://github.com/Bambijow/tethys/issues/26))
- **Source spec :** [RFC-007](../specs/2026-12-16-rfc-007-netcode-and-export.md), [RFC-001](../specs/2026-12-16-rfc-001-ecs-snapshots.md)
- **Dépendances :** `T-25`, `T-13`
- **Crates / Chemins :** `crates/tethys-net/`
- **Livrables :** Machine à états Rollback (`max_rollback_frames = 8`, délai d'input configurable, redondance d'inputs), échange checksum BLAKE3 tous les 30 ticks, resynchronisation snapshot zstd en cas de divergence cross-ISA (`NetDesyncRecovered`), intégration rollback audio.
- **Acceptation :** 3 600 ticks en réseau simulé (100 ms RTT, 5 % perte) avec 0 désynchronisation ; désynchronisation injectée détectée et réparée en <= 30 ticks.

### `T-27` — `tethys-net` : Mode Client-Side Prediction & Server Reconciliation (16–64j) ([#27](https://github.com/Bambijow/tethys/issues/27))
- **Source spec :** [RFC-007](../specs/2026-12-16-rfc-007-netcode-and-export.md)
- **Dépendances :** `T-25`
- **Crates / Chemins :** `crates/tethys-net/`
- **Livrables :** Serveur autoritaire headless `tethys-sim`, filtrage d'intérêt spatial (AOI), snapshots différentiels 20–30 Hz, prédiction locale joueur + réconciliation fluide.
- **Acceptation :** Test headless simulé à 32 clients concurrents sans dérive de budget CPU serveur (< 10 ms/tick serveur).

### `T-28` — `tethys export` : Format `.tpack` & Exports Standalone Linux, Windows, WebGPU ([#28](https://github.com/Bambijow/tethys/issues/28))
- **Source spec :** [RFC-007](../specs/2026-12-16-rfc-007-netcode-and-export.md)
- **Dépendances :** `T-17`, `T-26`, `T-27`
- **Crates / Chemins :** `crates/tethys-cli/`, `crates/tethys-assets/`, `.github/workflows/release.yml`
- **Livrables :** Empaqueteur `.tpack` (aligné 16 octets, checksum BLAKE3, shaders SPIR-V/WGSL précompilés, bytecode Luau précompilé), binaire runner standalone sans `tethys-mcp` / `libslang` / `egui` / `asset.ingest`, génération bundle WebGPU (`index.html` + `.wasm` + `.tpack`), CI cross-platform Linux + Windows + `wasm32`.
- **Acceptation :** Taille binaire <= 25 Mo natif et <= 8 Mo Wasm gzip ; test CI vérifiant l'absence totale des symboles dev/MCP/Slang dans les binaires exportés.

### `T-29` — Vertical Slice A (1.0 Complet) : Diorama HD-2D co-construit par Essaim d'Agents ([#29](https://github.com/Bambijow/tethys/issues/29))
- **Source spec :** [RFC-000](../specs/2026-12-16-rfc-000-architecture-1-0.md)
- **Dépendances :** `T-20`, `T-22`, `T-23`, `T-24`, `T-28`
- **Crates / Chemins :** `examples/slice-hd2d/`
- **Livrables :** Jeu vitrine complet HD-2D (Radiance Cascades 2D, Tilt-Shift DoF, TSR MIT sans ghosting, physique `rapier2d`, IA/bot grille 2D, UI `taffy`, audio `kira`), validé par `critic.play` + `argus.lighting_audit` et exporté Linux/Windows/WebGPU.
- **Acceptation :** >= 60 FPS en 1080p (`indie_standard`), export WebGPU jouable dans un navigateur, 100 % des contrats `critic.play` au vert.

### `T-30` — Vertical Slice B (1.0 Complet) : Arène 3D Stylisée Multijoueur + Suite de Conformance 1.0 ([#30](https://github.com/Bambijow/tethys/issues/30))
- **Source spec :** [RFC-000](../specs/2026-12-16-rfc-000-architecture-1-0.md)
- **Dépendances :** `T-21`, `T-22`, `T-23`, `T-24`, `T-26`, `T-28`
- **Crates / Chemins :** `examples/slice-3d/`, `tests/conformance/`
- **Livrables :** Jeu vitrine 3D stylisé complet (`.glb` squelettiques, `rapier3d`, NavMesh 3D, GI Zero-Bake SDF/Probes, SDSM, TSR MIT, Rollback 2 joueurs testé en réseau simulé et réel), documentation SDK Luau + schéma MCP figé `v1.0.0`, suite de conformance CI 1.0.
- **Acceptation (Exit Gate 1.0) :** Tous les budgets de [RFC-000 §5](../specs/2026-12-16-rfc-000-architecture-1-0.md) passent en CI ; les deux Vertical Slices A & B s'exportent et tournent sur Linux, Windows et WebGPU.

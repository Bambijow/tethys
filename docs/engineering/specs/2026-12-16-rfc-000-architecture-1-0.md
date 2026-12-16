# RFC-000 : Tethys 1.0 — Architecture Globale & Invariants Système

- **Statut :** Verrouillé (Accepté)
- **Issues GitHub :** [#1](https://github.com/Bambijow/tethys/issues/1), [#15](https://github.com/Bambijow/tethys/issues/15), [#16](https://github.com/Bambijow/tethys/issues/16), [#29](https://github.com/Bambijow/tethys/issues/29), [#30](https://github.com/Bambijow/tethys/issues/30)
- **Version cible :** Tethys 1.0
- **Licence :** Double licence MIT / Apache-2.0
- **Dépôt :** `https://github.com/Bambijow/tethys`
- **Portée :** Contrat fondateur du workspace Rust, frontière Simulation/Présentation, politique de déterminisme, budgets de performance, cibles d'export et critères de sortie (Exit Gates) de la 1.0.

---

## 1. Vision & Principes Non Négociables

**Tethys** est un moteur de jeu Open Source en Rust conçu dès la première ligne de code pour être **piloté par des essaims d'agents IA via MCP**, sans éditeur visuel lourd pour humains.

### Invariants architecturaux absolus
1. **Séparation hermétique en deux plans :** Le **Plan Simulation** ne dépend **jamais** de `wgpu`, d'un contexte fenêtre/OS, d'un pilote audio, ni de `libslang`. Il compile et s'exécute 100 % sur CPU (y compris en CI Linux sans GPU) à **> 5 000 ticks/s** par instance.
2. **Zéro singleton global :** Aucun `static mut`, `OnceLock` mutable de jeu, ni état global dans `tethys-ecs` ou `tethys-sim`. Un processus unique exécute **16 à 32 `SimWorld` isolés en parallèle** via `rayon`, chacun étant strictement **mono-thread** pendant son tick.
3. **Boucle « Zero-Cargo » pour les agents :** Les agents IA ne recompilent jamais de Rust lors de l'itération gameplay/scène/shader. Le binaire moteur est précompilé ; la logique gameplay tourne en **Luau `--!strict` stateless** (< 5 ms de hot-reload), les scènes en **JSON canonique**, et les shaders en **Shader Slang (`Slang-Core`)**.
4. **Un seul espace 3D unifié, deux backends physiques :** Le rendu et les transformations partagent un repère 3D unifié (main droite, Y-up, 1 unité = 1 mètre) couvrant **2D pure, 2.5D, HD-2D et 3D stylisé**. La physique expose une façade unifiée adossée à `rapier2d` (profils 2D/2.5D/HD-2D) et `rapier3d` (profils 3D).
5. **100 % Open Source propre :** Aucun binaire propriétaire dans le dépôt principal. Tous les crates et dépendances de la 1.0 sont compatibles MIT / Apache-2.0 / Zlib / BSD.
6. **Stripping complet à l'export :** Les crates dev/agentiques (`tethys-mcp`, `tethys-assets` ingest, `libslang`, UI Reviewer `egui`) ne sont jamais liés dans les binaires standalone exportés des jeux finaux.

---

## 2. Topologie du Workspace Cargo 1.0

```text
tethys/
├── Cargo.toml                     # Workspace root (Rust Edition 2024, MSRV pinned)
├── crates/
│   ├── tethys-core/               # Types fondamentaux POD, Handle<T>, Math (glam strict), Hash (BLAKE3), FixedTick, Errors
│   ├── tethys-ecs/                # RFC-001 : ECS maison paginé 4 KiB, dirty-bitsets, snapshots < 0.2 ms
│   ├── tethys-sim/                # RFC-002 : FixedMain, Transform3D, Physics 2D/3D, Animation, NavMesh/Grid, UI (taffy)
│   ├── tethys-script/             # RFC-002 : VM Luau (--!strict, stateless, fuel metering, batch API)
│   ├── tethys-scene/              # RFC-003 : JSON canonique, JSON Schema, Prefabs/Layers, 3-way semantic merge
│   ├── tethys-argus/              # RFC-004 : Flight Recorder hybride, critic.check, critic.play, traçage causal
│   ├── tethys-net/                # RFC-007 : QUIC/WebTransport, Rollback 2–8j + Prediction/Reconciliation 16–64j
│   ├── tethys-render/             # RFC-006 : Render-Graph + RHI wgpu (Tier-0 + hooks Tier-1), Slang-Core, Zero-Bake Raster, TSR MIT
│   ├── tethys-audio/              # RFC-006 : Audio événementiel rollback-safe (kira)
│   ├── tethys-player/             # RFC-006 : Player / Reviewer natif (< 1 s boot, egui sur swapchain wgpu)
│   ├── tethys-assets/             # RFC-005 : Quarantaine asset.ingest, cache BLAKE3, LODs/colliders/SDF, manifeste JSON
│   ├── tethys-mcp/                # RFC-003 : Serveur MCP stdio+HTTP/SSE, pool SimSession CoW, argus.screenshot
│   └── tethys-cli/                # Binaire unifié `tethys` (mcp, play, check, ingest, export)
├── docs/engineering/specs/        # RFC-000 à RFC-007
└── docs/engineering/plans/        # Roadmap & découpage en tickets
```

### Règle de graphe de dépendances (vérifiée en CI via `cargo-deny` / script de graphe)
* **Plan Simulation (`tethys-core`, `tethys-ecs`, `tethys-sim`, `tethys-script`, `tethys-scene`, `tethys-argus`, `tethys-net`)** : interdiction formelle d'importer `tethys-render`, `tethys-audio`, `tethys-player`, `wgpu`, `winit`, `egui`, `kira`, ou `slang`.
* **Plan Présentation (`tethys-render`, `tethys-audio`, `tethys-player`)** : ne mute **jamais** directement `SimWorld`. Consomme uniquement un `RenderSnapshot` / `AudioFrameCommands` immuable extrait entre deux ticks.

---

## 3. Politique de Déterminisme 1.0

1. **Intra-ISA 100 % bit-à-bit (invariant bloquant CI) :**
   * Pour une cible binaire donnée (ex. `x86_64-unknown-linux-gnu`), la même scène initiale + même seed RNG (`ChaCha8Rng`) + même flux d'inputs produit un hash BLAKE3 d'état strictement identique à tout tick $T$, que l'exécution soit continue ou entrecoupée de rollbacks/restores.
2. **Déterminisme structurel cross-ISA (best-in-class sans fixed-point intégral) :**
   * `rapier2d` et `rapier3d` compilés avec la feature `enhanced-determinism` (`libm`).
   * Contraction FMA matérielle non portable désactivée pour les crates du Plan Simulation (`-C target-feature=-fma` / absence de `mul_add` matériel divergent dans les opérations critiques).
   * Interdiction de `std::collections::HashMap` / `HashSet` dans le Plan Simulation (vérifié par `clippy::disallowed_types` : utiliser `BTreeMap`, `IndexMap` avec hasher déterministe `ahash`/`rustc-hash` à seed fixe, ou `Vec` trié).
   * Ordonnancement explicite des systèmes en DAG linéaire déterministe ; toute ambiguïté d'ordre est rejetée à la construction du schedule.
3. **Filet de sécurité réseau cross-ISA :**
   * En mode Rollback P2P (2–8 joueurs), échange d'un checksum BLAKE3 périodique (tous les 30 ticks) ; en cas de divergence cross-ISA (ex. Windows x86_64 ↔ WebAssembly), resynchronisation automatique par snapshot complet sans rupture de partie.

---

## 4. Cibles d'Export & Matrice de Support 1.0

| Cible | Statut 1.0 | Backend Rendu | Audio | Netcode | CI Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Linux x86_64** | **Tier-1** | `wgpu` (Vulkan + Lavapipe headless) | `kira` | QUIC / WebTransport | Complet (tests + benchs + Lavapipe screenshots) |
| **Windows x86_64** | **Tier-1** | `wgpu` (DX12 / Vulkan) | `kira` | QUIC / WebTransport | Complet (build + tests déterminisme + export) |
| **WebGPU (`wasm32-unknown-unknown`)** | **Tier-1** | `wgpu` (WebGPU) | WebAudio (`kira`) | WebTransport | Build Wasm + tests headless + validation WGSL |
| **macOS (ARM64/x86_64)** | **Post-1.0** | `wgpu` (Metal, compatible par design) | `kira` | QUIC | Hors CI bloquante 1.0 |

---

## 5. Budgets de Performance & Qualité (Contracts CI)

| Métrique | Cible 1.0 | Condition de mesure |
| :--- | :--- | :--- |
| Vitesse simulation headless | **>= 5 000 ticks/s** | Scène benchmark 1 000 entités dynamiques + physique, 1 cœur CPU |
| Snapshot ECS incrémental (dirty pages) | **<= 0,20 ms** (P99) | 5 000 entités actives, 20 % mutées/tick |
| Validation pré-vol `critic.check` | **<= 15 ms** | Patch scène + script Luau `--!strict` + compile-check Slang |
| Hot-reload script Luau | **<= 5 ms** | Parse + bytecode + rebind stateless |
| Démarrage Player / Reviewer | **<= 1 000 ms** | Cold launch vers première frame jouable |
| Rendu Indé Standard (1080p) | **>= 60 FPS** | Profil 2D/HD-2D et 3D stylisé sur iGPU milieu de gamme / Steam Deck |
| Taille binaire export standalone | **<= 25 Mo** (natif), **<= 8 Mo** (Wasm gzip) | Sans assets jeu, toolchain dev strippée |

---

## 6. Explicitement Hors Périmètre 1.0 (Différé V1.5+)

* Éditeur visuel humain complet (gizmos 3D, éditeurs nodaux, docking IDE).
* Ray Tracing matériel (`VK_KHR_ray_tracing_pipeline`, `Ray Query`, ReSTIR).
* Path Tracing complet et oracle perceptuel FLIP (`argus.audit_raster`).
* NVIDIA Streamline / DLSS et AMD FSR FFI natif *(les traits RHI et le pipeline Prepass+MV+ReactiveMask sont toutefois câblés dès la 1.0)*.
* Physique 3D intégralement en virgule fixe (fixed-point).
* CI et packaging officiel macOS.
* Support VM Gameplay WebAssembly (option V2 pour modules natifs lourds).

---

## 7. Exit Gates de la Version 1.0 (Definition of Done)

La 1.0 est considérée livrée uniquement lorsque **les deux jeux témoins (Vertical Slices)** suivants sont construits, testés et validés de bout en bout par des agents IA via `tethys-mcp` et jouables par un humain dans `tethys-player` ainsi qu'en exports Linux, Windows et WebGPU :

1. **Vertical Slice A — Diorama HD-2D / 2D :** Un mini action-platformer / diorama HD-2D avec physique `rapier2d`, flipbooks sprites avec normales, Radiance Cascades 2D, Tilt-Shift DoF, UI HUD `taffy`, audio événementiel et bots de playtest `critic.play`.
2. **Vertical Slice B — Arène 3D Stylisée :** Un mini jeu d'action top-down/TPS 3D avec assets `.glb` squelettiques ingérés par `asset.ingest`, physique `rapier3d`, NavMesh 3D, GI 3D dynamique Zero-Bake + SDSM + TSR MIT, et session multijoueur Rollback 2 joueurs fonctionnelle.

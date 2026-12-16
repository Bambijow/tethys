# RFC-007 : `tethys-net` & Export Standalone 1.0

- **Statut :** Verrouillé (Accepté)
- **Issues GitHub :** [#25](https://github.com/Bambijow/tethys/issues/25), [#26](https://github.com/Bambijow/tethys/issues/26), [#27](https://github.com/Bambijow/tethys/issues/27), [#28](https://github.com/Bambijow/tethys/issues/28)
- **Crates :** `tethys-net`, `tethys-cli` (commande `tethys export`)
- **Références :** [RFC-000](./2026-12-16-rfc-000-architecture-1-0.md), [RFC-001](./2026-12-16-rfc-001-ecs-snapshots.md), [RFC-002](./2026-12-16-rfc-002-sim-and-luau.md)

---

## 1. Transport Unifié (QUIC & WebTransport)

Pour supporter nativement le **cross-play Desktop (Linux/Windows) ↔ WebGPU (Navigateur)** sans maintenir deux piles réseau :
* **Transport natif :** QUIC (`quinn`) avec canaux multiplexés :
  * *Datagrams non fiables* pour les inputs par tick (redondance des $N$ derniers inputs par paquet) et les snapshots delta.
  * *Streams fiables ordonnés* pour le handshake, les événements de lobby, les checksums et les snapshots complets de resynchronisation.
* **Transport Web :** **WebTransport** (même sémantique QUIC datagrams + streams depuis un navigateur WebAssembly).
* **Relais léger MIT (`tethys-relay`) :** Petit binaire Rust (< 5 Mo) permettant le NAT traversal / relais d'inputs pour les parties indés sans louer de serveurs dédiés coûteux.

---

## 2. Deux Modes Multijoueur Adaptés aux Genres Indés

Plutôt qu'une promesse unique irréaliste, `tethys-net` expose **deux topologies explicites** configurables dans `project.toml`, reposant toutes deux sur le même `tethys-sim` déterministe :

### 2.1 Mode A — Rollback Netcode Déterministe (2 à 8 joueurs)
* **Cas d'usage :** Co-op action, versus, party-game, platformer multijoueur, roguelite co-op.
* **Fonctionnement :**
  * Prédiction locale des inputs distants (répétition du dernier input reçu).
  * Fenêtre de rollback bornée (défaut : `max_rollback_frames = 8`, délai d'input configurable `0..3` frames).
  * À la réception d'un input distant différent de la prédiction au tick $T_{old}$, `tethys-ecs` + `tethys-sim` restaure le snapshot exact du tick $T_{old}$ et re-simule jusqu'au tick courant (<= 8 ticks × < 0,2 ms = < 1,6 ms).
* **Filet de sécurité Cross-ISA (Anti-Désynchro) :**
  * Tous les 30 ticks, les pairs échangent le `world.state_hash()` BLAKE3 (32 octets) du dernier tick confirmé.
  * En cas de divergence (ex. micro-écart flottant cross-ISA entre Windows x86_64 et Wasm), l'hôte (pair autoritaire de référence) envoie un **snapshot compressé (zstd) de resynchronisation** sur le stream fiable ; le client resynchronise proprement et logue un événement `NetDesyncRecovered` dans `open-argus`.

### 2.2 Mode B — Client-Side Prediction + Server Reconciliation (16 à 64 joueurs)
* **Cas d'usage :** Arènes 3D, survie co-op large, batailles/mini-MMO indés.
* **Fonctionnement :**
  * Un serveur autoritaire headless exécute exactement le même `tethys-sim` sans GPU.
  * Les clients prédisent localement leur propre joueur et reçoivent des **snapshots différentiels d'intérêt** (filtrés par portée spatiale / visibilité) du serveur à 20–30 Hz.
  * En cas d'écart sur le joueur local, réconciliation locale rapide depuis le dernier état confirmé serveur.
  * Évite totalement la *death spiral* d'un rollback global 64 joueurs.

---

## 3. Tests Réseau Déterministes dans `critic.play`

`tethys-net` fournit un **simulateur de réseau en mémoire** (latence configurable, jitter, perte de paquets %, réordonnancement) branché directement dans `critic.play` :
* Un agent IA peut tester une partie 2–4 joueurs en **100 % headless dans un seul processus** à vitesse accélérée avec 80 ms de latence simulée et 3 % de perte de paquets, et affirmer `zero_desync` + `max_rollback_depth <= 8`.

---

## 4. Pipeline d'Export Standalone (`tethys export`)

La commande `tethys export --target <linux-x64 | windows-x64 | webgpu> --release` produit un package distribuable propre **sans aucune dépendance dev/agentique** :

### 4.1 Ce qui est inclus vs strippé
| Composant | Binaire Dev (`tethys`) | Export Standalone Jeu |
| :--- | :---: | :---: |
| `tethys-ecs`, `tethys-sim`, `tethys-script` (Luau runtime) | Oui | **Oui** |
| `tethys-render` (`wgpu`), `tethys-audio` (`kira`), `tethys-net` | Oui | **Oui** |
| `tethys-mcp` (serveur MCP, sessions CoW) | Oui | **Strippé** |
| `tethys-assets` (pipeline `asset.ingest`, `meshoptimizer`, V-HACD, KTX2 encoder) | Oui | **Strippé** (seul le loader `.tpack` est inclus) |
| `libslang` (compilateur shaders) | Oui | **Strippé** (shaders précompilés SPIR-V / WGSL embarqués) |
| `tethys-player` UI Reviewer (`egui` Time-Travel / Approve) | Oui | **Strippé** (fenêtre jeu pure) |
| `luau-analyze` (analyseur statique) | Oui | **Strippé** (bytecode Luau précompilé) |

### 4.2 Packaging `.tpack`
* Tous les assets cuits (`.tmesh`, `.ktx2`, `.tanim`, `.taudio`), scènes JSON pré-résolues, bytecode Luau et shaders SPIR-V/WGSL sont empaquetés dans une archive indexée **`.tpack`** (alignée 16 octets, mmap natif sur Linux/Windows, fetch/streaming sur WebGPU) avec vérification d'intégrité BLAKE3.
* **Export WebGPU :** Génère un dossier prêt à déployer (`index.html`, `tethys_game.wasm`, `tethys_game.js`, `game.tpack`) avec headers COOP/COEP documentés et taille Wasm compressé gzip **<= 8 Mo**.

---

## 5. Critères d'Acceptation

1. Un test `critic.play` en réseau simulé (2 joueurs Rollback, 100 ms RTT, 5 % perte de paquets) sur le Vertical Slice B (Arène 3D) termine 3 600 ticks avec **0 désynchronisation** et des `state_hash()` finaux identiques.
2. Une désynchronisation artificiellement injectée sur un client Rollback est détectée en **<= 30 ticks** et corrigée automatiquement via resync snapshot.
3. `tethys export` produit des builds fonctionnels et vérifiés en CI pour **Linux x86_64**, **Windows x86_64** et **WebGPU**, respectant les budgets de taille (**<= 25 Mo** natif, **<= 8 Mo** Wasm gzip) et vérifiant l'absence totale des symboles `tethys_mcp` / `slang` / `egui` dans les binaires finaux.

# RFC-006 : `tethys-render`, `tethys-audio` & `tethys-player` — Plan Présentation 1.0

- **Statut :** Verrouillé (Accepté)
- **Issues GitHub :** [#10](https://github.com/Bambijow/tethys/issues/10), [#11](https://github.com/Bambijow/tethys/issues/11), [#12](https://github.com/Bambijow/tethys/issues/12), [#13](https://github.com/Bambijow/tethys/issues/13), [#14](https://github.com/Bambijow/tethys/issues/14), [#17](https://github.com/Bambijow/tethys/issues/17), [#18](https://github.com/Bambijow/tethys/issues/18), [#19](https://github.com/Bambijow/tethys/issues/19), [#20](https://github.com/Bambijow/tethys/issues/20), [#21](https://github.com/Bambijow/tethys/issues/21)
- **Crates :** `tethys-render`, `tethys-audio`, `tethys-player`
- **Références :** [RFC-000](./2026-12-16-rfc-000-architecture-1-0.md), [RFC-004](./2026-12-16-rfc-004-open-argus.md), [RFC-005](./2026-12-16-rfc-005-asset-ingest.md)

---

## 1. Contrat de Frontière Simulation → Présentation

Le Plan Présentation est un **consommateur pur en lecture seule**. Entre deux ticks `FixedMain`, `tethys-sim` extrait un `PresentationFrame` immuable contenant :
* Les transformations interpolées (entre tick $T-1$ et tick $T$ selon $\alpha \in [0, 1]$ pour l'affichage fluide à 60–240 Hz sans casser le `FixedMain`), et les transformées précédentes pour le calcul des **Motion Vectors 3D**.
* Les états de visibilité, matériaux, frames de flipbooks (`changed_this_frame: bool` pour le **Reactive Mask**), poses d'animation et primitives UI `taffy`.
* Les commandes audio émises (`AudioCmd { tick, entity_id, event_id, sound_handle, pos, volume, pitch }`).

---

## 2. RHI Fin, Render-Graph & Shader Slang (`tethys-render`)

### 2.1 Stratégie RHI 1.0 (Prête pour V1.5+)
* **Render-Graph déclaratif :** Chaque passe déclare ses ressources lues/écrites (textures, buffers, formats, états) ; le graphe gère automatiquement l'aliasing de mémoire transitoire, le culling des passes inutilisées et l'ordonnancement.
* **Backend unique 1.0 : `wgpu`** (Vulkan sur Linux/Lavapipe, DX12/Vulkan sur Windows, WebGPU sur navigateur ; Metal compatible nativement pour futur support macOS).
* **Hooks Tier-1 réservés (sans surcoût 1.0) :**
  * Trait `TemporalUpscaler` alimenté dès le jour 1 par : *Halton camera jitter, Linear Depth, 3D Motion Vectors, Reactive Mask*. Implémentation 1.0 : **TSR maison 100 % MIT** (compute shaders) ; extensions V1.5+ : AMD FSR FFI & NVIDIA Streamline/DLSS via handles natifs `wgpu-hal`.
  * Trait `LightingBackend` séparant l'évaluation GI/ombres (implémentation 1.0 : Zero-Bake Raster ; extensions V1.5+ : Ray Query / Path Tracer).

### 2.2 Langage de Shaders : Shader Slang (`Slang-Core`)
* Les agents et le moteur écrivent les shaders en **Shader Slang** sous un profil portable **`Slang-Core`** (validé par `critic.check`) qui compile vers **SPIR-V** (natif `wgpu`) et **WGSL** (WebGPU) avec export de la réflexion JSON des bindings.
* `libslang` est isolé dans le pipeline dev/build (`tethys-mcp` / `tethys-cli`) : les exports standalone embarquent exclusivement les shaders précompilés SPIR-V/WGSL.

---

## 3. Pipeline Unifié 2D / 2.5D / HD-2D / 3D & Rastérisation « Zero-Bake »

### 3.1 Épine dorsale : Clustered Forward+ avec Pré-passe Légère
1. **Prepass :** Profondeur matérielle + Normales encodées (octahedral 16-bit) + **Motion Vectors 3D** + **Reactive Mask** (masque 8-bit automatiquement rempli à `1.0` sur chaque pixel d'un sprite flipbook ayant changé de frame, VFX/particules transparentes et surfaces animées en UV).
2. **Light Culling Compute (Clustered) :** Partitionnement frustum 3D (`16 × 9 × 24` clusters) pour centaines de lumières ponctuelles/spot dynamiques.
3. **Ombres Auto-Calibrées sans réglage manuel de biais (SDSM) :**
   * Compute shader min/max sur le tampon de profondeur à chaque frame pour resserrer automatiquement les 3–4 cascades d'ombres directionnelles (*Sample Distribution Shadow Maps*).
   * Calcul automatique du *normal-offset bias* proportionnel à la taille texel de chaque cascade et à $\sin(\theta)$ de la normale.
4. **Illumination Globale « Zero-Bake » 100 % Dynamique :**
   * **2D / HD-2D :** **Radiance Cascades 2D** en compute shader (< 1 ms en 1080p) produisant une lumière globale douce, des pénombres exactes et de l'émissif sans aucune lightmap.
   * **3D :** Combinaison des **SDF locaux par maillage** (générés par `tethys-assets`) pour l'occlusion/ombres douces à moyenne portée + **Grille dynamique de sondes d'irradiance/réflexion** placées automatiquement par analyse de la topologie `StaticColliderSet` Rapier (garantissant zéro sonde coincée à l'intérieur d'un mur).
5. **Shading Forward+ Multi-Styles :** Permet dans la **même scène** PBR réaliste, Cel-Shading/Toon, dithering, matériaux transparents et **Sprite-Cards HD-2D** éclairées avec normal/emissive maps qui projettent et reçoivent de vraies ombres 3D.
6. **Anti-Aliasing & Spécificités Genres :**
   * **2D Pure :** Caméra orthographique *pixel-perfect*, sub-pixel snapping, filtrage `Nearest` ou analytique pixel-art, zéro jitter temporel.
   * **HD-2D :** Caméra perspective longue focale + **Tilt-Shift Bokeh Depth of Field** physique ; filtrage analytique *pixel-art anti-aliased* en UV sur les sprites pour éliminer tout scintillement (*shimmering*) sous TSR.
   * **3D & HD-2D :** Choix déclaratif entre **MSAA 4x** (ultra-net pour low-poly/stylisé) et **TSR maison 100 % MIT** (upscaling temporel + anti-aliasing).
7. **Post-Process & UI/HUD :** Tonemapping (AgX / ACES Filmic / Neutre stylisé), Bloom, rendu de l'arbre UI `taffy` (quads, 9-slice, texte MSDF via `glyphon`), puis overlays optionnels Argus (`set_of_mark`, wireframes colliders, heatmap overdraw).

### 3.2 Profils d'exécution 1.0 (déclaratifs dans `project.toml`)
1. **`web_lite` (WebGPU / iGPU faible) :** Clustered Forward+ + Radiance Cascades 2D + ombres 2 cascades + MSAA/FXAA (pas de SDF GI lourd).
2. **`indie_standard` (Défaut Desktop Linux/Windows) :** Pipeline Zero-Bake complet (SDSM + Radiance Cascades 2D ou GI 3D SDF/Probes + Prepass/MV/ReactiveMask + MSAA ou TSR MIT + Tilt-Shift DoF).

---

## 4. `tethys-audio` — Audio Événementiel Rollback-Safe

* Basé sur **`kira`** (compatible Linux, Windows et WebAudio sur Wasm).
* **Déduplication Rollback-Safe :** Maintient une fenêtre glissante des 128 derniers ticks d'événements déclenchés indexés par `(tick, entity_id, event_id)` :
  * Lors d'une re-simulation rollback (RFC-007), un événement déjà joué pour `(tick, entity_id, event_id)` est ignoré.
  * Si un événement précédemment joué n'existe plus après rollback (prédiction fausse), un *fade-out* rapide (15 ms) coupe proprement le son fantôme.
* Spatialisation 2D/3D (panning + atténuation distance basée sur la caméra active) + bus de mixage déclaratifs (`master`, `sfx`, `music`, `ui`).

---

## 5. `tethys-player` — Player / Reviewer Minimal (< 1 s au lancement)

Interface humaine ultra-légère en Rust pur (**`egui` rendu directement sur le swapchain `wgpu`** du jeu — zéro Electron, zéro éditeur de scène) :
1. **Lancement immédiat (< 1 000 ms) :** Ouvre directement le jeu jouable à la révision courante ou sur un ChangeSet proposé par un agent.
2. **Timeline Time-Travel :** Barre de scrubbing branchée directement en zéro-copie sur le Flight Recorder d'Argus (`Pause`, `Step ±1 tick`, `Scrub` instantané vers n'importe quel tick, `Take Control` pour rejouer manuellement à partir de la frame courante).
3. **Toggles Debug visuels :** Colliders 2D/3D, NavMesh, vecteurs vélocité, `Set-of-Mark`, vue Overdraw / GI Probes / Motion Vectors, compteurs FPS / tick µs / draw calls.
4. **Barre de revue agentique (`Approve / Diff / Revert`) :**
   * Affiche le résumé du `ChangeSet` en attente, son rapport `critic.play` (vert/rouge) et le diff sémantique lisible par entité/script.
   * **Approve** → promeut atomiquement le ChangeSet dans le workspace principal (et commit Git optionnel).
   * **Revert** → rejette et restaure instantanément l'état antérieur.

---

## 6. Critères d'Acceptation

1. Démarrage à froid de `tethys-player` sur les Vertical Slices A (HD-2D) et B (3D) en **<= 1 000 ms**.
2. Rendu des deux Vertical Slices à **>= 60 FPS en 1080p** en profil `indie_standard` (Desktop) et fonctionnement complet en profil `web_lite` sur navigateur WebGPU.
3. Un sprite flipbook HD-2D animé devant un décor 3D avec TSR MIT activé ne présente **aucun ghosting** (validation du Reactive Mask en vue debug + inspection visuelle).
4. Un rollback réseau de 6 frames ne déclenche **jamais** de double lecture audio sur les impacts (`tethys-audio`).

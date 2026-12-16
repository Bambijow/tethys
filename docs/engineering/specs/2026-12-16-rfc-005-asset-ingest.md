# RFC-005 : `tethys-assets` — Quarantaine & Ingestion Sémantique (`asset.ingest`)

- **Statut :** Verrouillé (Accepté)
- **Issues GitHub :** [#9](https://github.com/Bambijow/tethys/issues/9), [#21](https://github.com/Bambijow/tethys/issues/21)
- **Crate :** `tethys-assets` (outil dev/build ; au runtime standalone, seul le chargeur léger des artefacts compilés est lié)
- **Références :** [RFC-000](./2026-12-16-rfc-000-architecture-1-0.md), [RFC-003](./2026-12-16-rfc-003-scene-and-mcp.md), [RFC-006](./2026-12-16-rfc-006-presentation-render-audio-player.md)

---

## 1. Principe de Quarantaine

Aucun fichier brut (`.glb`, `.gltf`, `.aseprite`, `.png`, `.ktx2`, `.ogg`, `.wav`) n'est consommé directement par les agents IA ni par le runtime. Tout asset entrant passe par **`asset.ingest`** qui :
1. Valide et normalise la géométrie, les coordonnées et les formats.
2. Pré-calcule les artefacts dérivés coûteux (LODs, colliders Rapier, SDF par maillage, textures compressées GPU, atlas flipbooks).
3. Émet un **Manifeste Sémantique JSON compact** afin qu'un agent IA n'ait **jamais à deviner** les dimensions réelles, un nom d'os, une durée d'animation ou un slot matériau.

---

## 2. Formats Supportés en 1.0 & Pipeline de Normalisation

| Format source | Normalisation & Pré-calculs | Artefacts compilés (`.tethys/cooked/`) |
| :--- | :--- | :--- |
| **`.glb` / `.gltf`** | Vérification repère Y-up + échelle métrique (option `scale_override`), génération tangentes MikkTSpace si absentes, validation normales unitaires, détection de maillages *single-sided* / non-manifold, optimisation vertex cache + LOD0..LOD3 (`meshoptimizer`), génération enveloppes Rapier selon `collider_mode`, génération **SDF 3D local par maillage** (volume compact pour GI 3D Zero-Bake), extraction squelette & clips d'animation. | `*.tmesh` (binaire aligné), `*.tskel`, `*.tanim`, `*.tcol`, `*.tsdf` |
| **`.aseprite`** | Extraction des calques (option séparation `albedo` / `normal` / `emissive`), packing en atlas de sprites (padding anti-bleeding + préservation des pivots), extraction exacte des tags d'animation et durées en ms/ticks. | `*.tatlas` + `*.ktx2` + `*.tflipbook` |
| **`.png` / `.ktx2`** | Détection sRGB vs Linéaire (albedo/emissive vs normal/roughness/metalness), génération mipmaps (ou désactivation explicite `filter: "nearest"` pour pixel-art), compression GPU **KTX2 / Basis Universal (UASTC / ETC1S)** transcodable BC7/ASTC/WebGPU. | `*.ktx2` |
| **`.ogg` / `.wav`** | Normalisation métadonnées (sample rate 48 kHz, canaux, durée exacte, boucle points), encodage Vorbis/Opus ou PCM léger selon taille (< 1 s SFX vs musique streamée). | `*.taudio` |

---

## 3. Politique de Colliders (Anti-Piège V-HACD)

Pour éviter que la décomposition convexe ne bouche des portes ou des pièces intérieures, chaque mesh 3D possède un `collider_mode` déclaratif dans son sidecar `.import.json` (avec défaut intelligent) :
* **`trimesh_static`** *(défaut pour décors/environnements)* : Maillage triangulaire exact pour `StaticColliderSet` Rapier (préserve 100 % des ouvertures, escaliers et couloirs).
* **`convex_hull`** *(défaut pour petits props dynamiques)* : Enveloppe convexe unique rapide.
* **`compound_vhacd`** *(opt-in pour props dynamiques concaves)* : Décomposition en $N$ enveloppes convexes (max 16 hulls par défaut) avec rapport du taux d'erreur volumétrique dans le manifeste.
* **`primitive_fit`** : Ajustement automatique Capsule / Box / Sphere (idéal pour personnages et projectiles).
* **`none`** : Visuel pur (feuillage, VFX).

---

## 4. Cache Content-Addressed (BLAKE3)

Pour ne jamais bloquer un essaim d'agents lors de ré-ingestions :
* Clé de cache : `BLAKE3(source_bytes || import_options_canonical_json || ingest_pipeline_version)`.
* Si la clé existe dans `.tethys/cache/`, l'ingestion est instantanée (**< 2 ms**).
* L'ingestion parallèle traite plusieurs assets sur le pool `rayon` sans jamais bloquer les `SimSession` actives.
* **Mode rapide (`fast_preview: true`) :** Autorise la génération synchrone du manifeste + LOD0 + collider en < 100 ms, et calcule le SDF 3D haute résolution + compression KTX2 UASTC en tâche de fond (avec fallback immédiat sur texture non compressée pendant le dev).

---

## 5. Contrat du Manifeste Sémantique JSON (`*.manifest.json`)

Exemple de sortie exposée par `asset.manifest` (cible **< 250 tokens** par asset) :

```json
{
  "asset_id": "characters/knight.glb",
  "content_hash": "b3_9e1c4a...",
  "kind": "mesh_rigged",
  "bounds_m": { "min": [-0.38, 0.0, -0.32], "max": [0.38, 1.82, 0.32], "size": [0.76, 1.82, 0.64] },
  "pivot": "bottom_center",
  "lods": [
    { "level": 0, "triangles": 4820 },
    { "level": 1, "triangles": 2140 },
    { "level": 2, "triangles": 890 }
  ],
  "collider": { "mode": "primitive_fit", "shape": "capsule", "radius_m": 0.35, "half_height_m": 0.56 },
  "materials": ["armor_steel", "cape_cloth"],
  "skeleton": {
    "bone_count": 28,
    "sockets": ["hand_r", "hand_l", "head", "root"],
    "hierarchy_compact": "root>hips>(spine>chest>(head,shoulder_l>hand_l,shoulder_r>hand_r),thigh_l>foot_l,thigh_r>foot_r)"
  },
  "animations": [
    { "name": "idle", "duration_s": 1.6, "ticks_60hz": 96, "loop": true },
    { "name": "slash_01", "duration_s": 0.45, "ticks_60hz": 27, "loop": false, "markers": [{ "name": "hitbox_open", "tick": 9 }, { "name": "hitbox_close", "tick": 16 }] }
  ],
  "warnings": []
}
```

### Avertissements automatiques remontés aux agents (`warnings`)
* `EXTREME_SCALE` (entité > 100 m ou < 0,01 m — erreur d'export Blender cm vs m).
* `OPEN_NON_MANIFOLD_WALL` (risque de fuite de lumière en GI Zero-Bake).
* `MISSING_NORMAL_MAP_ON_HD2D_SPRITE` (signalé si le profil projet est `Hd2D`).
* `HIGH_TRIANGLE_DENSITY` (risque de gaspillage de quads GPU sur petits props).

---

## 6. Critères d'Acceptation

1. L'ingestion de 20 assets (`.glb`, `.aseprite`, `.png`, `.ogg`) produit des manifestes valides contre le JSON Schema et 100 % des noms d'os/animations/matériaux correspondent exactement aux artefacts compilés.
2. Une seconde exécution sur les mêmes fichiers atteint **100 % de cache hit BLAKE3** en **< 5 ms** total.
3. Un `.glb` de décor contenant une porte ouverte ingéré avec `trimesh_static` reste traversable dans `rapier3d` lors d'un `critic.play`.
4. Un `.aseprite` avec calques `albedo` + `normal` et 3 tags d'animation produit un atlas + `*.tflipbook` directement utilisable dans le Vertical Slice HD-2D.

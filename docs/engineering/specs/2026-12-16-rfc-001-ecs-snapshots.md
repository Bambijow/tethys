# RFC-001 : `tethys-ecs` — Noyau ECS Paginé Déterministe & Snapshot Engine (< 0,2 ms)

- **Statut :** Verrouillé (Accepté)
- **Issues GitHub :** [#2](https://github.com/Bambijow/tethys/issues/2), [#3](https://github.com/Bambijow/tethys/issues/3), [#26](https://github.com/Bambijow/tethys/issues/26)
- **Crate :** `tethys-ecs` (dépend uniquement de `tethys-core`, `bytemuck`, `blake3`)
- **Référence parente :** [RFC-000](./2026-12-16-rfc-000-architecture-1-0.md)

---

## 1. Objectif & Contraintes

Fournir un ECS Rust maison compact (~2 000–3 000 LOC), 100 % déterministe, sans dépendance à `bevy_ecs`, conçu autour de deux cas d'usage critiques :
1. **Snapshots incrémentaux et restaurations en < 0,2 ms (P99)** pour le Flight Recorder d'Argus, le Time-Travel dans le Player et le Rollback Netcode.
2. **Exécution parallèle de 16 à 32 `World` totalement isolés** dans un même processus CPU (mono-thread par `World`).

---

## 2. Modèle d'Identité & Registre Déterministe

### 2.1 `EntityId` (64 bits, stable et sérialisable)
```rust
#[repr(C)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Pod, Zeroable)]
pub struct EntityId {
    pub index: u32,       // Slot dans la table d'entités (0..MAX_ENTITIES)
    pub generation: u32,  // Incrémenté à chaque despawn (jamais 0 pour une entité vivante)
}
```
* **Allocateur déterministe :** Free-list FIFO déterministe (`VecDeque<u32>` ou ring buffer de slots libérés). L'allocateur lui-même fait partie intégrante de l'état snapshotté afin qu'un `spawn()` après rollback retourne **exactement** le même `EntityId`.
* **Clé sémantique externe :** La correspondance `StableName ("door_corridor_12") <-> EntityId` est maintenue dans une table d'index bidirectionnelle déterministe (`BTreeMap`) hors des colonnes chaudes POD.

### 2.2 `ComponentId` (zéro `std::any::TypeId`)
* Aucun `TypeId` n'est utilisé pour l'ordonnancement, le hashing ou la sérialisation.
* Chaque composant enregistré dans un `ComponentRegistry` reçoit un **`ComponentId(u16)`** explicitement assigné par schéma (plage `0..1023` réservée aux composants natifs `tethys-sim`, plage `1024..65535` assignée dans l'ordre lexicographique du schéma de composants gameplay Luau).
* Les types de composants dynamiques de simulation doivent implémenter `SimComponent: Copy + Pod + Zeroable + 'static` (alignement $\le 16$ octets, taille fixe connue à l'enregistrement).
* **Données de taille variable (chaînes, assets, meshes) :** Jamais stockées en `String`/`Vec` dans un composant chaud. Référencées via des `Handle<T>` (`u32`) pointant vers une `AssetRegistry` / `Interner` immuable partagé en `Arc` entre `SimSession`s.

---

## 3. Architecture Mémoire Paginée & Dirty-Tracking

Au lieu d'archetypes complexes difficiles à restaurer par copie mémoire brute, `tethys-ecs` utilise un **Sparse-Set dense paginé** par `ComponentId` :

```text
ComponentColumn (pour un ComponentId donné, stride = S octets)
├── sparse_pages : Vec<Option<Box<[u32; 1024]>>>   # entity.index -> dense_index (u32::MAX si absent)
├── dense_entities : PagedBuffer<EntityId>          # pages fixes de 4 KiB
├── dense_data     : PagedBuffer<u8>                # pages fixes de 4 KiB (éléments alignés)
├── len            : u32                            # nombre d'instances vivantes
└── dirty_pages    : BitVec                         # 1 bit par page 4 KiB modifiée depuis le dernier snapshot
```

### Invariants de performance mémoire
1. **Granularité de page = 4 096 octets (4 KiB).**
2. **Écriture traquée :** Tout accès mutable (`get_mut`, `iter_mut`, `insert`, `remove`, `swap_remove`) marque automatiquement les bits correspondants dans `dirty_pages` (y compris la page `sparse_pages` et la page `dense_entities` si la structure a changé).
3. **Swap-remove déterministe :** La suppression d'un composant échange le dernier élément dense avec l'élément supprimé en O(1), marquant exactement au plus 2 pages sales.
4. **Itération cache-friendly :** Les requêtes multi-composants (`Query<(&Transform3D, &mut Velocity3D)>`) itèrent sur la plus petite colonne dense (ordre dense déterministe) et résolvent les autres colonnes en O(1) via `sparse_pages`.

---

## 4. Mécanisme de Snapshot, Delta & Restore

### 4.1 Deux niveaux de capture
1. **`WorldDelta` (capture par tick, budget <= 0,20 ms) :**
   * Contient uniquement : `tick: u64`, `entity_alloc_delta`, et pour chaque `ComponentColumn` ayant au moins 1 page sale : `(component_id, new_len, Vec<(page_idx, [u8; 4096])>)`.
   * Après capture, `clear_dirty_bits()` remet tous les bitsets à zéro en O(pages / 64).
   * Stocké directement dans un ring-buffer binaire pré-alloué en RAM (zéro allocation `malloc` en régime établi).
2. **`WorldKeyframe` (snapshot complet) :**
   * Copie plate contiguë de toutes les pages actives + métadonnées allocateur + état RNG (`ChaCha8Rng` state) + blob binaire du sous-système physique (voir RFC-002).
   * Permet de restaurer un `World` en une suite de `memcpy` directs dans les pages pré-allouées.

### 4.2 Restauration & Time-Travel
* **Restore exact vers un `WorldKeyframe` :** O(pages vivantes), ~0,1–0,3 ms sans réallocation si le buffer cible est déjà dimensionné.
* **Restore vers un tick arbitraire $T$ (Argus / Player) :**
  1. Charger le `WorldKeyframe` le plus proche $\le T$ (espacement configurable, défaut $K = 60$ ticks).
  2. Si seule l'inspection lecture seule de l'état ECS est demandée (`argus.diff_entity`), appliquer les `WorldDelta` de $T_{key}$ à $T$ (purs `memcpy` de pages sales, **< 0,5 ms** sans re-simuler).
  3. Si une reprise de simulation/branchement depuis $T$ est demandée, restaurer le keyframe $T_{key}$ (incluant physique Rapier) et re-simuler au plus $K - 1$ ticks avec les inputs enregistrés (< 12 ms à 5 000 ticks/s).

### 4.3 Hashing d'État Déterministe (`world.state_hash()`)
* Calcule un hash **BLAKE3** en parcourant les `ComponentId` par ordre croissant, puis les colonnes denses (uniquement les `len * stride` octets actifs, jamais les octets de padding non initialisés — tout composant POD est garanti sans octets de padding non initialisés via `bytemuck::Pod`), + état de l'allocateur d'entités + état RNG.
* Utilisé par :
  * Tests CI de déterminisme bit-à-bit.
  * Checksums réseau anti-désynchro (RFC-007).
  * Invalidation et déduplication dans `open-argus`.

---

## 5. Ressources & Événements Déterministes

* **`SimResource` :** Stockage typé déterministe pour les singletons de niveau `World` (ex. `SimClock`, `WorldBounds`, `GlobalRng`), également soumis au contrat `Pod` ou `Snapshotable` (sérialisation plate sans allocation dans un buffer dédié).
* **`EventQueue<T: Pod>` :** File double-buffer déterministe vidée explicitement à une barrière fixe de `FixedMain` (jamais d'état résiduel invisible entre ticks). Snapshottée avec le `World`.
* **Interdiction d'état caché :** Les systèmes (`Fn(&mut SimWorld)`) sont stateless ; toute persistance inter-ticks passe obligatoirement par un `SimComponent` ou une `SimResource`.

---

## 6. Critères d'Acceptation & Benchmarks CI

1. **Benchmark Snapshot (`cargo bench -p tethys-ecs`) :** Sur 5 000 entités (6 composants POD chacun), avec 20 % des entités mutées par tick, `capture_delta()` s'exécute en **<= 0,20 ms (P99)** avec **0 allocation heap** en boucle chaude.
2. **Test d'équivalence Restore :** Après 1 000 ticks de mutations aléatoires (spawn, despawn, add/remove components), un `restore(keyframe)` + ré-application des deltas produit exactement le même `state_hash()` BLAKE3 bit-à-bit.
3. **Test d'isolation parallèle :** 32 `World` exécutés simultanément sur `rayon` avec la même seed et les mêmes inputs produisent 32 `state_hash()` strictement identiques.
4. **Sécurité mémoire :** Suite de tests passée sous **Miri** pour toute routine `unsafe` dans `PagedBuffer` / `bytemuck`.

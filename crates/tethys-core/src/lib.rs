//! Core deterministic types, math, and simulation primitives for Tethys.

#![deny(missing_docs)]

// Keep workspace foundation dependencies wired until T2 populates core modules.
#[allow(unused_imports)]
use {blake3 as _, bytemuck as _, glam as _, rand_chacha as _, rand_core as _, thiserror as _};

#[cfg(test)]
mod tests {
    #[test]
    fn workspace_smoke_test() {
        let v = glam::Vec3::new(1.0, 2.0, 3.0);
        assert_eq!(v.x + v.y, v.z);
    }
}

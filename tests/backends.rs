//! The scalar implementation and the CPU's SHA-1 instructions must agree.
//!
//! On a machine with the instructions, the scalar path never runs. But every
//! target without a hardware backend uses it. This test selects it and
//! compares the two paths against *each other*. That is stronger than two runs
//! of the suite against the same constants, because a difference between the
//! paths appears directly.

use std::hint::black_box;
use std::time::{Duration, Instant};

use sha1dc::{Collision, Digest, Hasher};

fn scalar() -> Hasher {
    Hasher::builder().internal_scalar_backend().build()
}

/// Hashes with both backends and returns the result that they agree on.
#[track_caller]
fn both(data: &[u8]) -> Result<Digest, Collision> {
    let mut auto = Hasher::new();
    auto.update(data);
    let auto = auto.finalize();

    let mut soft = scalar();
    soft.update(data);
    let soft = soft.finalize();

    match (&auto, &soft) {
        (Ok(a), Ok(s)) => assert_eq!(a, s, "backends disagree on a clean digest"),
        (Err(a), Err(s)) => assert_eq!(a, s, "backends disagree on a collision"),
        _ => panic!("one backend flagged a collision and the other did not"),
    }
    auto
}

/// Every length over several blocks. This covers the padding and the block
/// loop.
#[test]
fn backends_agree_on_every_length() {
    for n in 0..=600 {
        let data: Vec<u8> = (0..n).map(|i| ((i * 31 + n * 7) % 256) as u8).collect();
        both(&data).expect("no collision");
    }
}

/// A real collision runs `ensure_states` and the DV loop. The two backends
/// differ there.
#[test]
fn backends_agree_on_the_known_collisions() {
    for name in [
        "sha-mbles-1.bin",
        "sha-mbles-2.bin",
        "sha1_reducedsha_coll.bin",
        "shattered-1.pdf",
        "shattered-2.pdf",
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(name);
        let Ok(data) = std::fs::read(path) else {
            continue; // the shattered PDFs are excluded from the published crate
        };
        let result = both(&data);
        if name != "sha1_reducedsha_coll.bin" {
            assert!(result.is_err(), "{name} should be flagged");
        }
    }
}

/// The other builder options must also apply to the scalar path.
#[test]
fn backends_agree_with_detection_options() {
    let Ok(data) = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sha-mbles-1.bin"),
    ) else {
        return;
    };

    for use_ubc in [true, false] {
        // Both hasher types, because they use different paths on detection.
        let mitigating = |scalar: bool| {
            let mut b = Hasher::builder().internal_use_ubc(use_ubc);
            if scalar {
                b = b.internal_scalar_backend();
            }
            let mut h = b.build_mitigating();
            h.update(&data);
            h.finalize()
        };
        assert_eq!(
            mitigating(false).unwrap_err(),
            mitigating(true).unwrap_err(),
            "mitigating, ubc={use_ubc}"
        );

        let plain = |scalar: bool| {
            let mut b = Hasher::builder().internal_use_ubc(use_ubc);
            if scalar {
                b = b.internal_scalar_backend();
            }
            let mut h = b.build();
            h.update(&data);
            h.finalize()
        };
        assert_eq!(
            plain(false).unwrap_err(),
            plain(true).unwrap_err(),
            "plain, ubc={use_ubc}"
        );
    }
}

/// The CPU's instructions must not be far slower than the scalar code.
///
/// Built with `-C target-cpu=native`, they once were, by over 100 times
/// on some Intel CPUs, with every digest still right: AVX2 code inlined next to
/// them left the upper halves of the vector registers in use. The bound is wide
/// because only a fault of that size matters here, not a noisy machine. A CPU
/// without that penalty passes either way.
///
/// Ignored by default, as it means nothing without optimisation:
/// `RUSTFLAGS='-C target-cpu=native' cargo test --release -- --ignored`.
#[test]
#[ignore = "needs an optimised build"]
fn hardware_is_not_far_slower_than_scalar() {
    /// The best of 20 runs, each of enough messages for the clock to resolve.
    fn fastest(data: &[u8], hasher: fn() -> Hasher) -> Duration {
        (0..20)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..(1 << 16) / data.len() {
                    let mut h = hasher();
                    h.update(black_box(data));
                    let _ = black_box(h.finalize());
                }
                start.elapsed()
            })
            .min()
            .unwrap()
    }

    // One block, a few and many, which take different paths into the loop.
    for len in [40, 200, 1 << 16] {
        let data: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
        let (auto, soft) = (fastest(&data, Hasher::new), fastest(&data, scalar));
        assert!(
            auto < soft * 4,
            "{len}-byte messages took {auto:?} on the default backend and {soft:?} on the scalar one"
        );
    }
}

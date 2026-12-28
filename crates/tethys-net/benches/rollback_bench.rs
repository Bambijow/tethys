//! Criterion benchmark stub for 8-frame rollback performance (populated in follow-up integration).

use criterion::{Criterion, criterion_group, criterion_main};

fn rollback_bench_stub(c: &mut Criterion) {
    c.bench_function("rollback_stub_noop", |b| {
        b.iter(|| core::hint::black_box(0u64));
    });
}

criterion_group!(benches, rollback_bench_stub);
criterion_main!(benches);

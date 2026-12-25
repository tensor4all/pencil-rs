use std::cell::Cell;

use super::alloc::AllocHook;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum InjectionMode {
    Observe,
    Fail,
}

#[derive(Clone, Copy)]
struct Injection {
    size: usize,
    align: usize,
    mode: InjectionMode,
    matched: usize,
    failed: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    pub alloc: usize,
    pub alloc_zeroed: usize,
    pub realloc: usize,
    pub total_bytes: usize,
    pub max_request_bytes: usize,
}

impl Stats {
    pub const ZERO: Self = Self {
        alloc: 0,
        alloc_zeroed: 0,
        realloc: 0,
        total_bytes: 0,
        max_request_bytes: 0,
    };
}

thread_local! {
    static INJECTION: Cell<Option<Injection>> = const { Cell::new(None) };
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static STATS: Cell<Stats> = const { Cell::new(Stats::ZERO) };
}

pub struct TlsStats;

// SAFETY: accesses only const-initialized Cell thread-locals; never unwinds or allocates.
unsafe impl AllocHook for TlsStats {
    fn on_alloc(kind: usize, size: usize, align: usize) -> bool {
        TRACKING.with(|tracking| {
            if !tracking.get() {
                return;
            }
            STATS.with(|stats| {
                let mut current = stats.get();
                match kind {
                    0 => current.alloc += 1,
                    1 => current.alloc_zeroed += 1,
                    _ => current.realloc += 1,
                }
                current.total_bytes += size;
                current.max_request_bytes = current.max_request_bytes.max(size);
                stats.set(current);
            });
        });
        INJECTION.with(|cell| {
            let Some(mut injection) = cell.get() else {
                return false;
            };
            if injection.size != size || injection.align != align {
                return false;
            }
            injection.matched += 1;
            let fail = injection.mode == InjectionMode::Fail && injection.failed == 0;
            if fail {
                injection.failed += 1;
            }
            cell.set(Some(injection));
            fail
        })
    }
}

pub fn measure<R>(operation: impl FnOnce() -> R) -> (R, Stats) {
    TRACKING.with(|tracking| tracking.set(false));
    STATS.with(|stats| stats.set(Stats::ZERO));
    TRACKING.with(|tracking| tracking.set(true));
    let result = operation();
    TRACKING.with(|tracking| tracking.set(false));
    (result, STATS.with(Cell::get))
}

pub fn with_injection<T>(
    mode: InjectionMode,
    size: usize,
    align: usize,
    operation: impl FnOnce() -> T,
) -> (T, usize, usize) {
    INJECTION.with(|cell| {
        cell.set(Some(Injection {
            size,
            align,
            mode,
            matched: 0,
            failed: 0,
        }));
    });
    let result = operation();
    let injection = INJECTION.with(Cell::get).expect("injection state");
    INJECTION.with(|cell| cell.set(None));
    (result, injection.matched, injection.failed)
}

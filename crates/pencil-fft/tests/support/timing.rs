use std::time::Duration;

use pencil_fft::MpiFftRunReport;

pub(crate) fn assert_timing<const N: usize>(
    report: &MpiFftRunReport<N>,
    stages: usize,
    initial: Option<bool>,
    case: &str,
) {
    let timing = report
        .timing
        .as_ref()
        .unwrap_or_else(|| panic!("{case}: the run reported no timing"));
    assert_eq!(timing.stages.len(), stages, "{case}: active slot count");
    let mut slots = Duration::ZERO;
    for (i, slot) in timing.stages.iter().enumerate() {
        assert_eq!(slot.fft_calls, 1, "{case}: slot {i} holds one FFT phase");
        let between = u64::from(i + 1 < stages);
        match initial {
            None => assert!(
                (between..=between + u64::from(i == 0)).contains(&slot.transition_calls),
                "{case}: slot {i} holds {} transitions",
                slot.transition_calls
            ),
            Some(init) => assert_eq!(
                slot.transition_calls,
                between + u64::from(i == 0 && init),
                "{case}: slot {i} transitions"
            ),
        }
        assert!(
            slot.total >= slot.fft && slot.total >= slot.transpose,
            "{case}: slot {i} total"
        );
        let comm = &slot.communication;
        assert!(
            comm.pack <= slot.transpose
                && comm.unpack <= slot.transpose
                && comm.collective_wait <= slot.transpose,
            "{case}: slot {i} communication"
        );
        slots += slot.total;
    }
    assert!(slots <= timing.total, "{case}: slots exceed run total");
}

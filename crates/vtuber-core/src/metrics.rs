//! Latency statistics and event rates for runtime diagnostics and acceptance tests.
//!
//! [`FixedStats`] retains a fixed number of samples; [`RateCounter`] retains
//! event timestamps until they expire. Timestamp-based measurements use one
//! monotonic clock domain.

/// Fixed-size ring buffer for computing running statistics.
#[derive(Clone, Debug)]
pub struct FixedStats {
    buffer: Vec<f64>,
    capacity: usize,
    write_pos: usize,
    count: usize,
}

impl FixedStats {
    /// Create a new stats collector with the given capacity.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            buffer: vec![0.0; capacity],
            capacity,
            write_pos: 0,
            count: 0,
        }
    }

    /// Records a new value. A zero-capacity collector silently ignores values.
    pub fn record(&mut self, value: f64) {
        let Some(slot) = self.buffer.get_mut(self.write_pos) else {
            return; // capacity == 0
        };
        *slot = value;
        // The slot existed, so `capacity >= 1`; the modulo cannot divide by zero.
        self.write_pos = (self.write_pos + 1) % self.capacity;
        if self.count < self.capacity {
            self.count += 1;
        }
    }

    /// Number of values recorded (up to capacity).
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Mean of recorded values.
    #[must_use]
    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let sum: f64 = self.buffer.iter().take(self.count).sum();
        sum / self.count as f64
    }

    /// Minimum of recorded values.
    #[must_use]
    pub fn min(&self) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        self.buffer
            .iter()
            .take(self.count)
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    /// Maximum of recorded values.
    #[must_use]
    pub fn max(&self) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        self.buffer
            .iter()
            .take(self.count)
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Percentile (0.0 to 1.0) of recorded values.
    /// Uses nearest-rank method.
    ///
    /// Recorded values are ordered by [`f64::total_cmp`], so the ordering is
    /// total: `-0.0` sorts below `+0.0`, infinities sit outside the finite
    /// values, and a recorded `NaN` is kept and ordered along with the rest
    /// instead of being treated as equal to everything. A `NaN` can therefore
    /// be the value a percentile returns.
    #[must_use]
    pub fn percentile(&self, p: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let rank = (p * self.count as f64).ceil() as usize;
        let index = rank.saturating_sub(1).min(self.count - 1);
        let mut values: Vec<f64> = self.buffer.iter().take(self.count).copied().collect();
        // Only the requested rank is needed. `index` is in bounds because
        // `values` contains exactly `self.count` values and the count is nonzero.
        let (_, percentile, _) = values.select_nth_unstable_by(index, f64::total_cmp);
        *percentile
    }

    /// p50 (median).
    #[must_use]
    pub fn p50(&self) -> f64 {
        self.percentile(0.5)
    }

    /// p95.
    #[must_use]
    pub fn p95(&self) -> f64 {
        self.percentile(0.95)
    }

    /// Reset all recorded values.
    pub fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.write_pos = 0;
        self.count = 0;
    }
}

/// Pipeline stage timestamps for latency measurement.
///
/// All timestamps are in the same monotonic clock domain (nanoseconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct StageTimestamps {
    /// Frame captured from camera (nanoseconds, monotonic).
    pub captured_ns: u64,
    /// Inference completed (nanoseconds, monotonic).
    pub inference_done_ns: u64,
    /// Control frame produced (nanoseconds, monotonic).
    pub control_frame_ns: u64,
    /// Avatar pose applied (nanoseconds, monotonic).
    pub applied_ns: u64,
}

impl StageTimestamps {
    /// Frame-receipt-to-apply latency in milliseconds; excludes sensor and display delays.
    #[must_use]
    pub fn frame_received_to_apply_ms(&self) -> f64 {
        self.applied_ns.saturating_sub(self.captured_ns) as f64 / 1_000_000.0
    }

    /// Capture-to-inference-completion latency in milliseconds.
    #[must_use]
    pub fn capture_to_inference_ms(&self) -> f64 {
        self.inference_done_ns.saturating_sub(self.captured_ns) as f64 / 1_000_000.0
    }

    /// Apply delay (control frame to apply) in milliseconds.
    #[must_use]
    pub fn apply_delay_ms(&self) -> f64 {
        self.applied_ns.saturating_sub(self.control_frame_ns) as f64 / 1_000_000.0
    }
}

/// Rate counter using a time window.
#[derive(Clone, Debug, PartialEq)]
pub struct RateCounter {
    window_ns: u64,
    event_timestamps_ns: Vec<u64>,
}

impl RateCounter {
    /// Create a rate counter with the given window in nanoseconds.
    #[must_use]
    pub fn new(window_ns: u64) -> Self {
        Self {
            window_ns,
            event_timestamps_ns: Vec::new(),
        }
    }

    /// Records an event and removes timestamps older than its time window.
    pub fn record(&mut self, timestamp_ns: u64) {
        self.event_timestamps_ns.push(timestamp_ns);
        self.prune_expired_events(timestamp_ns);
    }

    /// Removes expired events, then calculates the retained count per second.
    ///
    /// The elapsed window is `min(now_ns, window_ns)`, measured from the clock
    /// origin until a full window has elapsed. An empty count or zero elapsed
    /// window returns zero.
    #[must_use]
    pub fn prune_and_calculate_rate_hz(&mut self, now_ns: u64) -> f64 {
        self.prune_expired_events(now_ns);
        if self.event_timestamps_ns.is_empty() {
            return 0.0;
        }
        let elapsed_window_ns = now_ns.min(self.window_ns);
        if elapsed_window_ns == 0 {
            return 0.0;
        }
        self.event_timestamps_ns.len() as f64 * 1_000_000_000.0 / elapsed_window_ns as f64
    }

    /// Removes timestamps before the saturating window cutoff, keeping its boundary.
    fn prune_expired_events(&mut self, now_ns: u64) {
        let cutoff = now_ns.saturating_sub(self.window_ns);
        self.event_timestamps_ns
            .retain(|&timestamp_ns| timestamp_ns >= cutoff);
    }

    /// Reset the counter.
    pub fn reset(&mut self) {
        self.event_timestamps_ns.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_stats_empty() {
        let stats = FixedStats::new(10);
        assert_eq!(stats.count(), 0);
        assert_eq!(stats.mean(), 0.0);
        assert_eq!(stats.p50(), 0.0);
        assert_eq!(stats.p95(), 0.0);
    }

    #[test]
    fn fixed_stats_single_value() {
        let mut stats = FixedStats::new(10);
        stats.record(5.0);
        assert_eq!(stats.count(), 1);
        assert_eq!(stats.mean(), 5.0);
        assert_eq!(stats.min(), 5.0);
        assert_eq!(stats.max(), 5.0);
        assert_eq!(stats.p50(), 5.0);
    }

    #[test]
    fn fixed_stats_multiple_values() {
        let mut stats = FixedStats::new(10);
        for i in 1..=10 {
            stats.record(i as f64);
        }
        assert_eq!(stats.count(), 10);
        assert_eq!(stats.mean(), 5.5);
        assert_eq!(stats.min(), 1.0);
        assert_eq!(stats.max(), 10.0);
        assert_eq!(stats.p50(), 5.0);
        assert!((stats.p95() - 10.0).abs() < 0.01);
    }

    #[test]
    fn fixed_stats_ring_buffer() {
        let mut stats = FixedStats::new(5);
        for i in 1..=10 {
            stats.record(i as f64);
        }
        // Only last 5 values: 6, 7, 8, 9, 10
        assert_eq!(stats.count(), 5);
        assert_eq!(stats.mean(), 8.0);
        assert_eq!(stats.min(), 6.0);
        assert_eq!(stats.max(), 10.0);
    }

    #[test]
    fn fixed_stats_reset() {
        let mut stats = FixedStats::new(10);
        stats.record(5.0);
        stats.reset();
        assert_eq!(stats.count(), 0);
        assert_eq!(stats.mean(), 0.0);
    }

    #[test]
    fn percentile_orders_nan_along_with_the_finite_values() {
        let mut stats = FixedStats::new(10);
        for value in [3.0, f64::NAN, 1.0, 2.0] {
            stats.record(value);
        }
        // total_cmp places a positive NaN above every positive finite value, so
        // the lowest three ranks are the finite ones in ascending order.
        assert_eq!(stats.percentile(0.25), 1.0);
        assert_eq!(stats.percentile(0.50), 2.0);
        assert_eq!(stats.percentile(0.75), 3.0);
        assert!(stats.percentile(1.0).is_nan());
    }

    #[test]
    fn percentile_follows_the_standard_total_cmp_order() {
        let mut stats = FixedStats::new(10);
        for value in [f64::INFINITY, -0.0, 1.0, f64::NEG_INFINITY, 0.0, f64::NAN] {
            stats.record(value);
        }
        // -inf, -0.0, 0.0, 1.0, +inf, NaN in total_cmp order.
        assert_eq!(stats.percentile(1.0 / 6.0), f64::NEG_INFINITY);
        assert!(stats.percentile(2.0 / 6.0).is_sign_negative());
        assert_eq!(stats.percentile(2.0 / 6.0), 0.0);
        assert!(stats.percentile(3.0 / 6.0).is_sign_positive());
        assert_eq!(stats.percentile(4.0 / 6.0), 1.0);
        assert_eq!(stats.percentile(5.0 / 6.0), f64::INFINITY);
        assert!(stats.percentile(1.0).is_nan());
    }

    #[test]
    fn stage_timestamps_measure_capture_and_apply_latencies() {
        let ts = StageTimestamps {
            captured_ns: 1_000_000_000,
            inference_done_ns: 1_020_000_000,
            control_frame_ns: 1_025_000_000,
            applied_ns: 1_030_000_000,
        };
        assert!((ts.frame_received_to_apply_ms() - 30.0).abs() < 0.01);
        assert!((ts.capture_to_inference_ms() - 20.0).abs() < 0.01);
        assert!((ts.apply_delay_ms() - 5.0).abs() < 0.01);
    }

    #[test]
    fn stage_latencies_are_zero_for_nonpositive_intervals() {
        let ts = StageTimestamps {
            captured_ns: 100,
            inference_done_ns: 50, // before capture
            control_frame_ns: 0,
            applied_ns: 0,
        };
        assert_eq!(ts.capture_to_inference_ms(), 0.0);
        assert_eq!(ts.apply_delay_ms(), 0.0);
    }

    #[test]
    fn rate_counter_empty() {
        let mut counter = RateCounter::new(1_000_000_000); // 1 second window
        assert_eq!(counter.prune_and_calculate_rate_hz(0), 0.0);
    }

    #[test]
    fn rate_counter_basic() {
        let mut counter = RateCounter::new(1_000_000_000); // 1 second window
        // Record 10 events over 1 second
        for i in 0..10 {
            counter.record(i * 100_000_000);
        }
        let rate = counter.prune_and_calculate_rate_hz(1_000_000_000);
        assert!((rate - 10.0).abs() < 0.1, "expected ~10 Hz, got {rate}");
    }

    #[test]
    fn rate_counter_excludes_expired_events() {
        let mut counter = RateCounter::new(1_000_000_000);
        counter.record(0);
        counter.record(1_500_000_000); // Removes the event at 0, now outside the window.
        // At 2 seconds, the cutoff is 1 second; the event at 1.5 seconds remains.
        let rate = counter.prune_and_calculate_rate_hz(2_000_000_000);
        assert!(
            (rate - 1.0).abs() < 0.1,
            "expected ~1 Hz after prune, got {rate}"
        );
    }

    #[test]
    fn rate_counter_reset() {
        let mut counter = RateCounter::new(1_000_000_000);
        counter.record(0);
        counter.reset();
        assert_eq!(counter.prune_and_calculate_rate_hz(0), 0.0);
    }
}

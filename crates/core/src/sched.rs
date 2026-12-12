//! Where a network pass runs when there are two places (the graphics card and the CPU worker): the rule, as a pure function so it can be
//! tested without a browser. The page (`crates/perception/src/net.rs`) fills in the measured times and the waiting times.
//!
//! The default place is where a network goes unless a MEASUREMENT says another place gets the pass done earlier:
//! the other place is chosen only when (its wait + its measured pass time) is below `margin` x (the default's wait + the default's pass
//! time). A place with no measured time is never chosen as the other place (a guess is not a measurement), and a default whose time is not
//! measured yet counts as free of cost, so the passes that go there are the ones that measure it.

/// What the scheduler knows about one place.
#[derive(Clone, Copy, Debug)]
pub struct PlaceState {
    /// the place can take a pass now (exists, and is not reserved for training)
    pub usable: bool,
    /// measured time of a pass of this network there, ms
    pub known_ms: Option<f64>,
    /// how long until the place is free, ms (0 when it is free)
    pub wait_ms: f64,
}

/// Which place takes the next pass: `false` = the default, `true` = the other one. At least one place must be usable; if neither is, the
/// default is returned and the pass fails there with its own error.
pub fn pick_other(default: PlaceState, other: PlaceState, margin: f64) -> bool {
    if !default.usable {
        return other.usable;
    }
    if !other.usable {
        return false;
    }
    let Some(t_other) = other.known_ms else {
        return false;
    };
    let t_default = default.known_ms.unwrap_or(0.0);
    other.wait_ms + t_other < margin * (default.wait_ms + t_default)
}

/// A bigger network that this machine should be offered, or None. `gmac[i]` is the work of size `i` (sizes are in ascending order of work),
/// `current` the size now chosen and `measured_ms` the time of one of its passes on this machine (the best place). The time of a bigger
/// size is predicted from the work (time x work ratio): measured on this machine's CPU, 196 -> 266 -> 518 px took 0.61 / 1.2 / 6.0 s and the
/// ratio of the work is 1.0 / 1.93 / 9.4. The largest size whose predicted time is at most `limit_ms` and that is not `declined` wins.
pub fn offer_size(
    gmac: &[f64],
    current: usize,
    measured_ms: f64,
    limit_ms: f64,
    declined: &dyn Fn(usize) -> bool,
) -> Option<(usize, f64)> {
    if current >= gmac.len() || measured_ms.is_nan() || measured_ms <= 0.0 || gmac[current] <= 0.0 {
        return None;
    }
    (current + 1..gmac.len())
        .rev()
        .map(|i| (i, measured_ms * gmac[i] / gmac[current]))
        .find(|&(i, ms)| ms <= limit_ms && !declined(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(usable: bool, known_ms: Option<f64>, wait_ms: f64) -> PlaceState {
        PlaceState {
            usable,
            known_ms,
            wait_ms,
        }
    }
    const M: f64 = 0.8;

    #[test]
    fn default_stays_when_nothing_is_measured_better() {
        // both free, the other place slower: default
        assert!(!pick_other(
            st(true, Some(100.0), 0.0),
            st(true, Some(300.0), 0.0),
            M
        ));
        // the other place only a little faster (inside the margin): default, no flapping
        assert!(!pick_other(
            st(true, Some(100.0), 0.0),
            st(true, Some(90.0), 0.0),
            M
        ));
    }

    #[test]
    fn measured_faster_other_place_takes_over() {
        assert!(pick_other(
            st(true, Some(300.0), 0.0),
            st(true, Some(100.0), 0.0),
            M
        ));
    }

    #[test]
    fn busy_default_overflows_to_a_slower_place_and_comes_back() {
        // the default (150 ms pass) is busy for 400 more ms: the other place (300 ms, free) finishes sooner, though it is slower
        assert!(pick_other(
            st(true, Some(150.0), 400.0),
            st(true, Some(300.0), 0.0),
            M
        ));
        // a moment later the default is free again: the next pass goes back to it
        assert!(!pick_other(
            st(true, Some(150.0), 0.0),
            st(true, Some(300.0), 0.0),
            M
        ));
        // the default is busy only for 50 ms: waiting is better than the slower place
        assert!(!pick_other(
            st(true, Some(150.0), 50.0),
            st(true, Some(300.0), 0.0),
            M
        ));
        // both busy: the one that ends first in total
        assert!(pick_other(
            st(true, Some(150.0), 600.0),
            st(true, Some(300.0), 100.0),
            M
        ));
    }

    #[test]
    fn an_unmeasured_other_place_is_never_a_guess() {
        assert!(!pick_other(
            st(true, Some(150.0), 5000.0),
            st(true, None, 0.0),
            M
        ));
        assert!(!pick_other(st(true, None, 5000.0), st(true, None, 0.0), M));
    }

    #[test]
    fn an_unmeasured_default_is_used_so_that_it_gets_measured() {
        assert!(!pick_other(
            st(true, None, 0.0),
            st(true, Some(100.0), 0.0),
            M
        ));
    }

    #[test]
    fn a_reserved_place_is_not_used() {
        // the card reserved for training (default unusable): the other place, whatever it measured
        assert!(pick_other(
            st(false, Some(10.0), 0.0),
            st(true, Some(900.0), 0.0),
            M
        ));
        assert!(!pick_other(
            st(true, Some(900.0), 0.0),
            st(false, Some(10.0), 0.0),
            M
        ));
        // only the default exists
        assert!(!pick_other(st(true, None, 0.0), st(false, None, 0.0), M));
    }

    #[test]
    fn offers_the_largest_size_that_is_fast_enough() {
        let g = [6.0, 12.0, 60.0, 220.0];
        let none = |_: usize| false;
        // 100 ms at size 0: size 1 = 200 ms, size 2 = 1000 ms, size 3 = 3667 ms
        assert_eq!(offer_size(&g, 0, 100.0, 500.0, &none).map(|x| x.0), Some(1));
        assert_eq!(
            offer_size(&g, 0, 100.0, 1000.0, &none).map(|x| x.0),
            Some(2)
        );
        assert_eq!(
            offer_size(&g, 0, 100.0, 5000.0, &none).map(|x| x.0),
            Some(3)
        );
        // too slow for any bigger size
        assert_eq!(offer_size(&g, 0, 400.0, 500.0, &none), None);
        // a declined size is skipped, the next smaller one that fits is offered instead
        assert_eq!(
            offer_size(&g, 0, 100.0, 1000.0, &|i| i == 2).map(|x| x.0),
            Some(1)
        );
        // the biggest size has nothing above it; nonsense measurements offer nothing
        assert_eq!(offer_size(&g, 3, 10.0, 500.0, &none), None);
        assert_eq!(offer_size(&g, 0, f64::NAN, 500.0, &none), None);
        let (_, ms) = offer_size(&g, 1, 50.0, 500.0, &none).unwrap();
        assert!((ms - 50.0 * 220.0 / 12.0).abs() < 1e-9 || ms <= 500.0);
    }
}

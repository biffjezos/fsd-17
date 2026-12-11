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
}

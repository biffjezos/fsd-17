//! Whether a network file may be loaded into the page at all.
//!
//! The page is a 32-bit wasm module (4 GB of address space, about 0.9 GB already used) and the tab holds a downloaded file several times
//! over while it is read, checked, kept and copied into the network (measured: 1.76 x for a 409 MB file in the tab, about 3 x for all
//! processes). A file that does not fit makes the tab crash, so the page refuses it BEFORE any byte is fetched and says where it can run.

/// Largest address space the page can use.
pub const WASM_LIMIT: f64 = 4.0e9;
/// What the page already holds without any network (code, memory, pictures).
pub const BASE_USE: f64 = 1.0e9;
/// How many times the tab holds a file while it is loaded.
pub const COPIES: f64 = 3.0;
/// Share of the device's memory one tab may take.
pub const DEVICE_SHARE: f64 = 0.75;
/// Files up to this size are always allowed (the small networks, 99 MB): they are what the page runs on every phone.
pub const ALWAYS_OK: f64 = 120.0e6;

/// The most bytes of ONE network file the page can load: `COPIES x file + BASE_USE` must stay within the smaller of the address space and
/// a share of the device's memory (`navigator.deviceMemory` in GB, absent in some browsers: then only the address space counts); never
/// below `ALWAYS_OK`.
pub fn local_limit(device_gb: Option<f64>) -> f64 {
    let room = match device_gb {
        Some(g) if g > 0.0 => WASM_LIMIT.min(g * 1.0e9 * DEVICE_SHARE),
        _ => WASM_LIMIT,
    };
    ((room - BASE_USE) / COPIES).max(ALWAYS_OK)
}

/// `Ok` when a file of `bytes` can be loaded here, else a short text with the numbers.
pub fn check_local(name: &str, bytes: f64, device_gb: Option<f64>) -> Result<(), String> {
    let limit = local_limit(device_gb);
    if bytes <= limit {
        return Ok(());
    }
    Err(format!(
        "{name} is {:.0} MB, this browser can load {:.0} MB",
        bytes / 1.0e6,
        limit / 1.0e6
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_base_network_fits_and_the_large_one_does_not() {
        // 390 MB (Base) and 1,341 MB (Large) on a browser that does not report its memory and on 8 GB and 4 GB phones
        for dev in [None, Some(8.0), Some(4.0)] {
            assert!(check_local("base", 389.9e6, dev).is_ok(), "{dev:?}");
            assert!(check_local("large", 1341.3e6, dev).is_err(), "{dev:?}");
        }
        // the small networks (99 MB) fit everywhere that has 1 GB or more
        assert!(check_local("small", 99.0e6, Some(2.0)).is_ok());
        // a 2 GB phone cannot take Base (3 x 390 MB + 1 GB > 1.5 GB)
        assert!(check_local("base", 389.9e6, Some(2.0)).is_err());
        // a device with almost no memory still gets the small networks, and nothing bigger
        assert_eq!(local_limit(Some(0.5)), ALWAYS_OK);
        assert!(check_local("x", 200.0e6, Some(0.5)).is_err());
    }

    #[test]
    fn the_message_has_both_numbers() {
        let e = check_local("a.safetensors", 1341.3e6, None).unwrap_err();
        assert!(e.contains("1341 MB") && e.contains("1000 MB"), "{e}");
    }
}

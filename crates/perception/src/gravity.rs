//! The phone's accelerometer/compass orientation as an "up" direction in camera axes (x right, y up, z forward), for the ego-motion chain:
//! pitch and roll of the camera are taken from gravity, only the turn about the vertical comes from the pictures.
use std::cell::{Cell, RefCell};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

/// A device-orientation listener kept alive.
type Handler = Closure<dyn FnMut(web_sys::DeviceOrientationEvent)>;

thread_local! {
    static UP: Cell<Option<[f64; 3]>> = const { Cell::new(None) };
    static STARTED: Cell<bool> = const { Cell::new(false) };
    /// the plain `deviceorientation` event is only used while the absolute one has never fired
    static SAW_ABSOLUTE: Cell<bool> = const { Cell::new(false) };
    static KEEP: RefCell<Vec<Handler>> = const { RefCell::new(Vec::new()) };
}

/// Starts listening (once). Chrome on Android needs no permission for these events.
pub fn start() {
    if STARTED.with(|s| s.replace(true)) {
        return;
    }
    for (name, absolute) in [
        ("deviceorientationabsolute", true),
        ("deviceorientation", false),
    ] {
        let c = Closure::<dyn FnMut(web_sys::DeviceOrientationEvent)>::new(
            move |e: web_sys::DeviceOrientationEvent| {
                if absolute {
                    SAW_ABSOLUTE.with(|s| s.set(true));
                } else if SAW_ABSOLUTE.with(Cell::get) {
                    return;
                }
                if let (Some(b), Some(g)) = (e.beta(), e.gamma()) {
                    UP.with(|u| u.set(Some(camera_up(b, g, screen_angle()))));
                }
            },
        );
        let _ = crate::win().add_event_listener_with_callback(name, c.as_ref().unchecked_ref());
        KEEP.with(|k| k.borrow_mut().push(c));
    }
}

/// The last measured up direction in camera axes, `None` before the first event or when the phone has no orientation sensor.
pub fn up() -> Option<[f64; 3]> {
    UP.with(Cell::get)
}

fn screen_angle() -> f64 {
    let s: JsValue = crate::win()
        .screen()
        .map(Into::into)
        .unwrap_or(JsValue::NULL);
    js_sys::Reflect::get(&s, &"orientation".into())
        .ok()
        .and_then(|o| js_sys::Reflect::get(&o, &"angle".into()).ok())
        .and_then(|a| a.as_f64())
        .unwrap_or(0.0)
}

/// Up in device axes from beta and gamma (degrees) is (-sin g cos b, sin b, cos g cos b); the back camera looks along -z of the device, and
/// the picture is turned with the screen (angle 0, 90, 180, 270).
fn camera_up(beta: f64, gamma: f64, angle: f64) -> [f64; 3] {
    let (b, g) = (beta.to_radians(), gamma.to_radians());
    let u = [-g.sin() * b.cos(), b.sin(), g.cos() * b.cos()];
    match (angle.rem_euclid(360.0) / 90.0).round() as i32 % 4 {
        1 => [-u[1], u[0], -u[2]],
        2 => [-u[0], -u[1], -u[2]],
        3 => [u[1], -u[0], -u[2]],
        _ => [u[0], u[1], -u[2]],
    }
}

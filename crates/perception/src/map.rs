//! Map view: OpenStreetMap tiles drawn on a canvas with the device position in the middle.
//! One finger pans, two fingers pan and zoom, the mouse wheel zooms. "Centre" (a button above the view selector)
//! puts the map back on the device and makes it follow the device again. No map library: this is the standard
//! "slippy map" arithmetic (Web Mercator, 256 px tiles) in Rust.

use crate::*;
use std::collections::HashMap;
use std::rc::Rc;

const TILE: f64 = 256.0;
const MIN_ZOOM: f64 = 2.0;
const MAX_ZOOM: f64 = 19.0;
/// The tile server's address; the OpenStreetMap tile usage policy applies (attribution is shown in the page).
const TILE_URL: &str = "https://tile.openstreetmap.org";

struct Tile {
    img: web_sys::HtmlImageElement,
    loaded: Rc<Cell<bool>>,
}

struct Device {
    lat: f64,
    lon: f64,
    accuracy: f64,
    heading: Option<f64>,
}

struct MapState {
    /// centre in normalised Web Mercator (0..1 across the world)
    cx: f64,
    cy: f64,
    zoom: f64,
    follow: bool,
    centred_once: bool,
    device: Option<Device>,
    tiles: HashMap<(i32, i64, i64), Tile>,
    /// pointer id -> position (css px)
    pointers: Vec<(i32, f64, f64)>,
    scheduled: bool,
}

thread_local! {
    static MAP: RefCell<MapState> = RefCell::new(MapState {
        cx: 0.5, cy: 0.35, zoom: 2.0, follow: true, centred_once: false, device: None,
        tiles: HashMap::new(), pointers: vec![], scheduled: false,
    });
    static ON: Cell<bool> = const { Cell::new(false) };
}

fn merc(lat: f64, lon: f64) -> (f64, f64) {
    let x = (lon + 180.0) / 360.0;
    let s = lat.to_radians().clamp(-1.4844, 1.4844).sin();
    let y = 0.5 - ((1.0 + s) / (1.0 - s)).ln() / (4.0 * std::f64::consts::PI);
    (x, y)
}

fn canvas_el() -> HtmlCanvasElement {
    el("fsd-map")
}

fn css_size() -> (f64, f64) {
    let c = canvas_el();
    (c.client_width() as f64, c.client_height() as f64)
}

/// Wires the pointer, wheel and resize handlers once.
pub fn init() {
    let c = canvas_el();
    let on = |name: &str, f: Box<dyn FnMut(web_sys::PointerEvent)>| {
        let cl = Closure::<dyn FnMut(web_sys::PointerEvent)>::new(f);
        let _ = c.add_event_listener_with_callback(name, cl.as_ref().unchecked_ref());
        cl.forget();
    };
    on("pointerdown", Box::new(|e| pointer_down(&e)));
    on("pointermove", Box::new(|e| pointer_move(&e)));
    on("pointerup", Box::new(|e| pointer_up(&e)));
    on("pointercancel", Box::new(|e| pointer_up(&e)));
    let wheel = Closure::<dyn FnMut(web_sys::WheelEvent)>::new(|e: web_sys::WheelEvent| {
        e.prevent_default();
        let (x, y) = (e.client_x() as f64, e.client_y() as f64);
        zoom_about(x, y, MAP.with(|m| m.borrow().zoom) - e.delta_y() * 0.0025);
    });
    let _ = c.add_event_listener_with_callback("wheel", wheel.as_ref().unchecked_ref());
    wheel.forget();
    let resize = Closure::<dyn FnMut()>::new(redraw);
    win().set_onresize(Some(resize.as_ref().unchecked_ref()));
    resize.forget();
}

/// The map canvas is shown (or hidden) with the map view.
pub fn show(on: bool) {
    ON.with(|o| o.set(on));
    set_class("stage", "map-on", on);
    set_class("map-attr", "d-none", !on);
    if on {
        redraw();
    }
}

/// A new GPS position: the dot moves, and the map follows it while it is in follow mode.
pub fn set_device(lat: f64, lon: f64, accuracy: f64, heading: Option<f64>) {
    MAP.with(|m| {
        let mut m = m.borrow_mut();
        m.device = Some(Device {
            lat,
            lon,
            accuracy,
            heading,
        });
        if m.follow || !m.centred_once {
            let (x, y) = merc(lat, lon);
            m.cx = x;
            m.cy = y;
            if !m.centred_once {
                m.zoom = 16.0;
                m.centred_once = true;
            }
        }
    });
    redraw();
}

/// The centre button: back to the device, and follow it again.
pub fn centre() {
    MAP.with(|m| {
        let mut m = m.borrow_mut();
        m.follow = true;
        if let Some(d) = &m.device {
            let (x, y) = merc(d.lat, d.lon);
            m.cx = x;
            m.cy = y;
        }
    });
    redraw();
}

fn pointer_down(e: &web_sys::PointerEvent) {
    let _ = canvas_el().set_pointer_capture(e.pointer_id());
    MAP.with(|m| {
        let mut m = m.borrow_mut();
        m.pointers.retain(|p| p.0 != e.pointer_id());
        m.pointers
            .push((e.pointer_id(), e.client_x() as f64, e.client_y() as f64));
    });
}

fn pointer_up(e: &web_sys::PointerEvent) {
    MAP.with(|m| m.borrow_mut().pointers.retain(|p| p.0 != e.pointer_id()));
}

fn pointer_move(e: &web_sys::PointerEvent) {
    let (w, h) = css_size();
    let (x, y) = (e.client_x() as f64, e.client_y() as f64);
    let moved = MAP.with(|m| {
        let mut m = m.borrow_mut();
        let Some(i) = m.pointers.iter().position(|p| p.0 == e.pointer_id()) else {
            return false;
        };
        let old = m.pointers.clone();
        m.pointers[i].1 = x;
        m.pointers[i].2 = y;
        let now = m.pointers.clone();
        let scale = TILE * m.zoom.exp2();
        match (old.len(), now.len()) {
            (1, 1) => {
                m.cx -= (x - old[0].1) / scale;
                m.cy = (m.cy - (y - old[0].2) / scale).clamp(0.0, 1.0);
            }
            (n, k) if n >= 2 && k >= 2 => {
                let (a0, b0, a1, b1) = (old[0], old[1], now[0], now[1]);
                let d0 = ((a0.1 - b0.1).powi(2) + (a0.2 - b0.2).powi(2))
                    .sqrt()
                    .max(1.0);
                let d1 = ((a1.1 - b1.1).powi(2) + (a1.2 - b1.2).powi(2))
                    .sqrt()
                    .max(1.0);
                let (m0x, m0y) = ((a0.1 + b0.1) / 2.0, (a0.2 + b0.2) / 2.0);
                let (m1x, m1y) = ((a1.1 + b1.1) / 2.0, (a1.2 + b1.2) / 2.0);
                // the world point under the old midpoint stays under the new midpoint
                let wx = m.cx + (m0x - w / 2.0) / scale;
                let wy = m.cy + (m0y - h / 2.0) / scale;
                m.zoom = (m.zoom + (d1 / d0).log2()).clamp(MIN_ZOOM, MAX_ZOOM);
                let ns = TILE * m.zoom.exp2();
                m.cx = wx - (m1x - w / 2.0) / ns;
                m.cy = (wy - (m1y - h / 2.0) / ns).clamp(0.0, 1.0);
            }
            _ => {}
        }
        m.follow = false;
        true
    });
    if moved {
        redraw();
    }
}

/// Zoom to `new_zoom` keeping the world point under (x, y) where it is.
fn zoom_about(x: f64, y: f64, new_zoom: f64) {
    let (w, h) = css_size();
    MAP.with(|m| {
        let mut m = m.borrow_mut();
        let s0 = TILE * m.zoom.exp2();
        let (wx, wy) = (m.cx + (x - w / 2.0) / s0, m.cy + (y - h / 2.0) / s0);
        m.zoom = new_zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        let s1 = TILE * m.zoom.exp2();
        m.cx = wx - (x - w / 2.0) / s1;
        m.cy = (wy - (y - h / 2.0) / s1).clamp(0.0, 1.0);
        m.follow = false;
    });
    redraw();
}

/// The browser reports the connection back: tiles that never arrived are forgotten (a failed tile stays in the table, so it is not
/// asked for again at every drawing) and the next drawing asks for them again.
pub fn connection_back() {
    MAP.with(|m| m.borrow_mut().tiles.retain(|_, t| t.loaded.get()));
    redraw();
}

/// Draws on the next animation frame (many events in a frame cost one draw).
pub fn redraw() {
    if !ON.with(Cell::get) {
        return;
    }
    let already = MAP.with(|m| std::mem::replace(&mut m.borrow_mut().scheduled, true));
    if already {
        return;
    }
    let cb = Closure::once_into_js(|| {
        MAP.with(|m| m.borrow_mut().scheduled = false);
        if ON.with(Cell::get) {
            let _ = draw();
        }
    });
    let _ = win().request_animation_frame(cb.unchecked_ref());
}

fn tile(m: &mut MapState, z: i32, x: i64, y: i64) -> Option<web_sys::HtmlImageElement> {
    if let Some(t) = m.tiles.get(&(z, x, y)) {
        return t.loaded.get().then(|| t.img.clone());
    }
    if m.tiles.len() > 400 {
        // forget the tiles of other zoom levels, then everything, to bound the memory
        m.tiles.retain(|k, _| k.0 == z);
        if m.tiles.len() > 300 {
            m.tiles.clear();
        }
    }
    let img = web_sys::HtmlImageElement::new().ok()?;
    let loaded = Rc::new(Cell::new(false));
    let flag = loaded.clone();
    let onload = Closure::once_into_js(move || {
        flag.set(true);
        redraw();
    });
    img.set_onload(Some(onload.unchecked_ref()));
    let url = format!("{TILE_URL}/{z}/{x}/{y}.png");
    // CORS mode first: a cross-origin isolated page (the multi-threaded build) may only show cross-origin pictures that arrive in
    // CORS mode or carry a resource policy. If the tile server refuses that, the second try is the plain request.
    img.set_cross_origin(Some("anonymous"));
    let retry_img = img.clone();
    let retry_url = url.clone();
    let onerror = Closure::once_into_js(move || {
        retry_img.set_onerror(None); // one retry only
        retry_img.set_cross_origin(None);
        retry_img.set_src(&retry_url);
    });
    img.set_onerror(Some(onerror.unchecked_ref()));
    img.set_src(&url);
    m.tiles.insert((z, x, y), Tile { img, loaded });
    None
}

fn draw() -> Result<(), JsValue> {
    let c = canvas_el();
    let dpr = win().device_pixel_ratio().max(1.0);
    let (w, h) = css_size();
    if w < 1.0 || h < 1.0 {
        return Ok(());
    }
    let (pw, ph) = ((w * dpr) as u32, (h * dpr) as u32);
    if c.width() != pw || c.height() != ph {
        c.set_width(pw);
        c.set_height(ph);
    }
    let ctx: CanvasRenderingContext2d = c.get_context("2d")?.ok_or("no 2d canvas")?.dyn_into()?;
    ctx.set_transform(dpr, 0.0, 0.0, dpr, 0.0, 0.0)?;
    ctx.set_fill_style_str("#0b0f16");
    ctx.fill_rect(0.0, 0.0, w, h);
    MAP.with(|mm| -> Result<(), JsValue> {
        let mut m = mm.borrow_mut();
        let z = m.zoom.floor().clamp(0.0, MAX_ZOOM) as i32;
        let n = 1i64 << z;
        let tile_px = TILE * (m.zoom - z as f64).exp2();
        let (tx, ty) = (m.cx * n as f64, m.cy * n as f64);
        let (x0, x1) = (
            (tx - w / 2.0 / tile_px).floor() as i64,
            (tx + w / 2.0 / tile_px).floor() as i64,
        );
        let (y0, y1) = (
            ((ty - h / 2.0 / tile_px).floor() as i64).max(0),
            ((ty + h / 2.0 / tile_px).floor() as i64).min(n - 1),
        );
        // a dark rendering of the light tiles
        let _ = js_sys::Reflect::set(
            ctx.as_ref(),
            &"filter".into(),
            &"invert(1) hue-rotate(180deg) brightness(.82) contrast(.92) saturate(.8)".into(),
        );
        for y in y0..=y1 {
            for x in x0..=x1 {
                let wrapped = x.rem_euclid(n);
                let (sx, sy) = (
                    (w / 2.0 + (x as f64 - tx) * tile_px).floor(),
                    (h / 2.0 + (y as f64 - ty) * tile_px).floor(),
                );
                let size = tile_px.ceil() + 1.0;
                if let Some(img) = tile(&mut m, z, wrapped, y) {
                    ctx.draw_image_with_html_image_element_and_dw_and_dh(
                        &img, sx, sy, size, size,
                    )?;
                } else if z > 0 {
                    // while a tile loads, show the quarter of its parent that covers it
                    if let Some(p) = tile(&mut m, z - 1, wrapped / 2, y / 2) {
                        let (qx, qy) = ((wrapped % 2) as f64 * 128.0, (y % 2) as f64 * 128.0);
                        ctx.draw_image_with_html_image_element_and_sw_and_sh_and_dx_and_dy_and_dw_and_dh(
                            &p, qx, qy, 128.0, 128.0, sx, sy, size, size,
                        )?;
                    }
                }
            }
        }
        let _ = js_sys::Reflect::set(ctx.as_ref(), &"filter".into(), &"none".into());
        // the device
        if let Some(d) = &m.device {
            let (dx, dy) = merc(d.lat, d.lon);
            let scale = TILE * m.zoom.exp2();
            let (sx, sy) = (
                w / 2.0 + (dx - m.cx) * scale,
                h / 2.0 + (dy - m.cy) * scale,
            );
            let mpp = 156_543.033_9 * d.lat.to_radians().cos() / m.zoom.exp2();
            let acc_px = d.accuracy / mpp;
            if acc_px > 10.0 {
                ctx.begin_path();
                ctx.arc(sx, sy, acc_px, 0.0, std::f64::consts::TAU)?;
                ctx.set_fill_style_str("rgba(62,106,225,.16)");
                ctx.fill();
                ctx.set_stroke_style_str("rgba(62,106,225,.5)");
                ctx.set_line_width(1.0);
                ctx.stroke();
            }
            if let Some(hd) = d.heading {
                let a = hd.to_radians() - std::f64::consts::FRAC_PI_2;
                ctx.begin_path();
                ctx.move_to(sx + a.cos() * 24.0, sy + a.sin() * 24.0);
                ctx.line_to(sx + (a + 2.5).cos() * 12.0, sy + (a + 2.5).sin() * 12.0);
                ctx.line_to(sx + (a - 2.5).cos() * 12.0, sy + (a - 2.5).sin() * 12.0);
                ctx.close_path();
                ctx.set_fill_style_str("rgba(62,106,225,.9)");
                ctx.fill();
            }
            ctx.begin_path();
            ctx.arc(sx, sy, 9.0, 0.0, std::f64::consts::TAU)?;
            ctx.set_fill_style_str("#fff");
            ctx.fill();
            ctx.begin_path();
            ctx.arc(sx, sy, 6.5, 0.0, std::f64::consts::TAU)?;
            ctx.set_fill_style_str("#3e6ae1");
            ctx.fill();
        } else {
            let note = GPS_NOTE.with(|n| n.borrow().clone());
            ctx.set_fill_style_str("#aab6ca");
            ctx.set_font("16px system-ui, sans-serif");
            ctx.set_text_align("center");
            ctx.fill_text(
                if note.is_empty() {
                    "Waiting for the GPS position…"
                } else {
                    &note
                },
                w / 2.0,
                h / 2.0,
            )?;
        }
        Ok(())
    })
}

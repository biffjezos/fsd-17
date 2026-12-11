//! Every user setting lives here and nowhere else.
//!
//! One table (`DEFS`) names each setting once: its key, its default and what it may hold. The value is kept in the browser's storage under
//! `fsd-<key>` and in one in-memory copy that only `set` writes, so all other code just asks (`get`, `is`, `flag`) and the state of the page
//! (button groups, switches, text fields) is a picture of this table, never a second copy. Adding a setting means adding one line to
//! `DEFS` and, if it needs one, a `data-group` / `data-setting` attribute in the page.
//!
//! Not settings: things that cannot or must not survive a reload (a chosen video file's bytes, the models' trained weights, which are
//! data and have their own storage).
use crate::storage;
use std::cell::RefCell;
use std::collections::HashMap;

/// What a setting may hold.
pub enum Kind {
    /// one of these texts (a button group)
    Choice(&'static [&'static str]),
    /// "1" or "0" (a switch)
    Flag,
    /// any text
    Text,
}

pub struct Def {
    pub key: &'static str,
    pub default: &'static str,
    pub kind: Kind,
}

const fn choice(key: &'static str, default: &'static str, values: &'static [&'static str]) -> Def {
    Def {
        key,
        default,
        kind: Kind::Choice(values),
    }
}
const fn flag(key: &'static str, on: bool) -> Def {
    Def {
        key,
        default: if on { "1" } else { "0" },
        kind: Kind::Flag,
    }
}
const fn text(key: &'static str, default: &'static str) -> Def {
    Def {
        key,
        default,
        kind: Kind::Text,
    }
}

/// The screens, in the order of the selector.
pub const VIEWS: &[&str] = &["camera", "seg", "depth", "map", "render", "quiet"];
const COLOURS: &[&str] = &["classes", "camera", "learned", "hidden"];
const SEGMENT_NAMES: &[&str] = &["ground", "houses", "signs", "green", "vehicles", "people"];

/// Every setting. The page's `data-group="<key>"` buttons and `data-setting="<key>"` switches are bound to these keys.
pub static DEFS: &[Def] = &[
    // compute
    choice("compute", "auto", &["auto", "cpu", "gpu"]),
    choice("threads", "all", &["all", "half"]),
    // where the picture comes from: the camera or a video file
    choice("source", "cam", &["cam", "file"]),
    // the networks
    choice("scene", "outdoor", &["outdoor", "indoor"]),
    choice("depthsize", "1", &["0", "1"]),
    choice("segsize", "1", &["0", "1"]),
    // how much of the computer the live loop may use: it rests this many times the length of a picture before the next one
    choice("power", "balanced", &["full", "balanced", "saving"]),
    choice("livenets", "view", &["view", "both"]),
    choice("motion", "off", &["off", "on"]),
    // the map and the memory
    choice("mapsize", "0", &["0", "1"]),
    choice("tile", "25", &["25", "12", "6"]),
    choice("camheight", "1.4", &["0", "1.2", "1.4", "1.6"]),
    text("fov-long", ""),
    // what is on the screen: the view, the view whose settings are open, camera or video file
    choice("view", "camera", VIEWS),
    choice("setview", "camera", VIEWS),
    choice("units", "kmh", &["kmh", "mph"]),
    flag("speed", true),
    flag("ui-live", true),
    flag("ui-train", true),
    flag("ui-status", true),
    flag("ui-viewbar", true),
    flag("ui-fs", true),
    flag("ui-build", true),
    flag("ui-legend", true),
    flag("ui-centre", true),
    flag("ui-menu", true),
    flag("ui-unit", true),
    flag("ui-hint", true),
    flag("ui-qclock", true),
    flag("ui-qdate", true),
    flag("ui-qplayer", true),
    flag("ui-qtitle", true),
    // colours of the Render view, one per segment
    choice("colseg", "ground", SEGMENT_NAMES),
    choice("colour-ground", "classes", COLOURS),
    choice("colour-houses", "classes", COLOURS),
    choice("colour-signs", "classes", COLOURS),
    choice("colour-green", "classes", COLOURS),
    choice("colour-vehicles", "classes", COLOURS),
    choice("colour-people", "classes", COLOURS),
    flag("reuse", true),
    // quiet view
    text("quiet-list", ""),
    flag("quiet-show", false),
    // development mode and training
    flag("dev", false),
    flag("train", false),
    flag("train-cam", false),
    flag("freeze", false),
    choice("trainsize", "tiny", &["tiny", "small", "medium"]),
    choice(
        "trainarch",
        "regression",
        &["regression", "diffusion", "baseline"],
    ),
    choice("trainseg", "ground", &["ground"]),
    choice("trainwhere", "local", &["local"]),
];

/// Keys that older builds used for the same settings: read once, when the new key has no value yet.
const LEGACY: &[(&str, &str)] = &[
    ("fsd-ground-size", "fsd-trainsize"),
    ("fsd-ground-arch", "fsd-trainarch"),
    ("fsd-ground-view", "fsd-colour-ground"),
    ("fsd-view-houses", "fsd-colour-houses"),
    ("fsd-view-signs", "fsd-colour-signs"),
    ("fsd-view-green", "fsd-colour-green"),
    ("fsd-view-vehicles", "fsd-colour-vehicles"),
    ("fsd-view-people", "fsd-colour-people"),
    ("fsd-ground-reuse", "fsd-reuse"),
    ("fsd-map", "fsd-mapsize"),
    ("fsd-cam-height", "fsd-camheight"),
    ("fsd-depth-tier", "fsd-depthsize"),
    ("fsd-seg-tier", "fsd-segsize"),
    ("fsd-ui-sw-speed", "fsd-speed"),
    ("fsd-ui-sw-ui-live", "fsd-ui-live"),
    ("fsd-ui-sw-ui-train", "fsd-ui-train"),
    ("fsd-ui-sw-ui-status", "fsd-ui-status"),
    ("fsd-ui-sw-ui-viewbar", "fsd-ui-viewbar"),
    ("fsd-ui-sw-ui-fs", "fsd-ui-fs"),
    ("fsd-ui-sw-ui-build", "fsd-ui-build"),
    ("fsd-ui-sw-ui-legend", "fsd-ui-legend"),
    ("fsd-ui-sw-ui-centre", "fsd-ui-centre"),
    ("fsd-playlist", "fsd-quiet-list"),
];

thread_local! {
    static VALUES: RefCell<HashMap<&'static str, String>> = RefCell::new(HashMap::new());
    static STORED: RefCell<std::collections::HashSet<&'static str>> = RefCell::new(std::collections::HashSet::new());
}

fn def(key: &str) -> Option<&'static Def> {
    DEFS.iter().find(|d| d.key == key)
}

fn valid(d: &Def, value: &str) -> bool {
    match d.kind {
        Kind::Choice(values) => values.contains(&value),
        Kind::Flag => value == "0" || value == "1",
        Kind::Text => true,
    }
}

fn storage_key(key: &str) -> String {
    format!("fsd-{key}")
}

/// Reads every setting from the browser's storage (and the keys older builds used); what is missing or not valid gets its default.
/// Called once, first thing at start-up.
pub fn init() {
    let st = storage();
    let read = |k: &str| st.as_ref().and_then(|s| s.get_item(k).ok().flatten());
    VALUES.with(|v| {
        let mut v = v.borrow_mut();
        for d in DEFS {
            let new_key = storage_key(d.key);
            let legacy = LEGACY.iter().find(|(_, n)| *n == new_key).map(|(o, _)| *o);
            let current = read(&new_key).filter(|x| valid(d, x));
            let old = if current.is_none() {
                legacy.and_then(read).filter(|x| valid(d, x))
            } else {
                None
            };
            if let (Some(value), Some(s)) = (&old, &st) {
                // an older build's value moves to the new key, so from now on there is one place
                let _ = s.set_item(&new_key, value);
            }
            let found = current.or(old);
            if found.is_some() {
                STORED.with(|s| s.borrow_mut().insert(d.key));
            }
            v.insert(d.key, found.unwrap_or_else(|| d.default.to_string()));
        }
    });
}

/// True when the setting has been given a value by the user (or an older build), as opposed to still having its default.
pub fn is_set(key: &str) -> bool {
    STORED.with(|s| s.borrow().contains(key))
}

/// The value of a setting.
pub fn get(key: &str) -> String {
    VALUES.with(|v| {
        v.borrow().get(key).cloned().unwrap_or_else(|| {
            debug_assert!(false, "unknown setting {key}");
            String::new()
        })
    })
}

/// True when the setting has this value.
pub fn is(key: &str, value: &str) -> bool {
    VALUES.with(|v| v.borrow().get(key).is_some_and(|x| x == value))
}

/// A switch: on or off.
pub fn on(key: &str) -> bool {
    is(key, "1")
}

/// A number setting; `None` when the text is empty or not a number.
pub fn number(key: &str) -> Option<f64> {
    get(key).parse().ok()
}

/// A choice setting that is a whole number (a size tier).
pub fn index(key: &str) -> usize {
    get(key).parse().unwrap_or(0)
}

/// Changes a setting and stores it. False (and nothing changes) for an unknown key or a value the setting cannot hold.
pub fn set(key: &str, value: &str) -> bool {
    let Some(d) = def(key).filter(|d| valid(d, value)) else {
        return false;
    };
    VALUES.with(|v| v.borrow_mut().insert(d.key, value.to_string()));
    STORED.with(|s| s.borrow_mut().insert(d.key));
    // a setting that cannot be stored is still applied for this visit, but never silently: the user is told it will be gone
    match storage() {
        Some(st) => {
            if let Err(e) = st.set_item(&storage_key(key), value) {
                crate::status(
                    &format!(
                        "NOT SAVED: the browser refused to store the setting {key} ({}). It is lost when the page reloads.",
                        crate::err_text(&e)
                    ),
                    true,
                );
            }
        }
        None => crate::status(
            &format!("NOT SAVED: this browser gives the page no storage, so {key} is lost when the page reloads."),
            true,
        ),
    }
    true
}

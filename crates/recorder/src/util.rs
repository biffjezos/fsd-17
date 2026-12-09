//! Small DOM and reflection helpers.

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

pub fn win() -> web_sys::Window {
    web_sys::window().expect("no window")
}
pub fn doc() -> web_sys::Document {
    win().document().expect("no document")
}
/// `performance.now()`: the one clock everything is stamped with.
pub fn now() -> f64 {
    win().performance().expect("no performance").now()
}
pub fn get(o: &JsValue, key: &str) -> JsValue {
    js_sys::Reflect::get(o, &JsValue::from_str(key)).unwrap_or(JsValue::UNDEFINED)
}
/// A finite number property, or None (missing, null, NaN).
pub fn num(o: &JsValue, key: &str) -> Option<f64> {
    get(o, key).as_f64().filter(|v| v.is_finite())
}
pub fn set(o: &JsValue, key: &str, v: impl Into<JsValue>) {
    let _ = js_sys::Reflect::set(o, &JsValue::from_str(key), &v.into());
}
pub fn obj() -> JsValue {
    js_sys::Object::new().into()
}
/// Call `o.method(args…)` through reflection (for APIs web-sys does not type, or only behind unstable flags).
pub fn call(o: &JsValue, method: &str, args: &[JsValue]) -> Result<JsValue, JsValue> {
    let f: js_sys::Function = get(o, method)
        .dyn_into()
        .map_err(|_| JsValue::from_str(&format!("{method} is not available")))?;
    let a = js_sys::Array::new();
    for x in args {
        a.push(x);
    }
    f.apply(o, &a)
}
pub fn el<T: JsCast>(id: &str) -> T {
    doc()
        .get_element_by_id(id)
        .unwrap_or_else(|| panic!("missing #{id}"))
        .dyn_into::<T>()
        .unwrap_or_else(|_| panic!("#{id} has the wrong type"))
}

//! The picked picture or video survives a restart: its bytes are kept in the browser's Cache storage (a file input cannot be filled
//! from a path, and a page may not reopen a file by name), and put back into the file input when the page starts, so the name
//! shows and every function that reads the input works unchanged.
use crate::{call, get, win};
use js_sys::{Array, Object, Reflect};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

const CACHE: &str = "fsd-files";
const KEY: &str = "/fsd-last-file";

fn global(name: &str) -> js_sys::Function {
    get(&win().into(), name).unchecked_into()
}

async fn cache_named(name: &str) -> Result<JsValue, JsValue> {
    let storage = get(&win().into(), "caches");
    if storage.is_undefined() {
        return Err("this browser has no cache storage".into());
    }
    let p: js_sys::Promise = call(&storage, "open", &[name.into()])?.dyn_into()?;
    JsFuture::from(p).await
}

async fn cache() -> Result<JsValue, JsValue> {
    cache_named(CACHE).await
}

/// Stores bytes (a trained model) under `key` in the cache called `name`, with one short text `meta` next to them. The browser's
/// settings storage (about 5 MB for everything) is not the place for data: a full one makes every setting fail to save.
pub(crate) async fn put_bytes(
    name: &str,
    key: &str,
    bytes: &[u8],
    meta: &str,
) -> Result<(), JsValue> {
    let headers = Object::new();
    Reflect::set(&headers, &"x-meta".into(), &meta.into())?;
    let init = Object::new();
    Reflect::set(&init, &"headers".into(), &headers)?;
    let body = js_sys::Uint8Array::from(bytes);
    let response = Reflect::construct(&global("Response"), &Array::of2(&body, &init))?;
    let c = cache_named(name).await?;
    let p: js_sys::Promise = call(&c, "put", &[key.into(), response])?.dyn_into()?;
    JsFuture::from(p).await?;
    Ok(())
}

/// The bytes and the text stored by `put_bytes`, if there are any.
pub(crate) async fn get_bytes(name: &str, key: &str) -> Result<Option<(Vec<u8>, String)>, JsValue> {
    let c = cache_named(name).await?;
    let p: js_sys::Promise = call(&c, "match", &[key.into()])?.dyn_into()?;
    let response = JsFuture::from(p).await?;
    if response.is_undefined() || response.is_null() {
        return Ok(None);
    }
    let meta = call(&get(&response, "headers"), "get", &["x-meta".into()])?
        .as_string()
        .unwrap_or_default();
    let b: js_sys::Promise = call(&response, "arrayBuffer", &[])?.dyn_into()?;
    let buf = JsFuture::from(b).await?;
    Ok(Some((js_sys::Uint8Array::new(&buf).to_vec(), meta)))
}

/// Keeps `file` (replacing the one before). The caller says so when this fails (a full disk, a private window).
pub(crate) async fn save(file: &web_sys::File) -> Result<(), JsValue> {
    let headers = Object::new();
    Reflect::set(
        &headers,
        &"x-name".into(),
        &js_sys::encode_uri_component(&file.name()).into(),
    )?;
    Reflect::set(&headers, &"content-type".into(), &file.type_().into())?;
    let init = Object::new();
    Reflect::set(&init, &"headers".into(), &headers)?;
    let args = Array::of2(file.as_ref(), &init);
    let response = Reflect::construct(&global("Response"), &args)?;
    let c = cache().await?;
    let p: js_sys::Promise = call(&c, "put", &[KEY.into(), response])?.dyn_into()?;
    JsFuture::from(p).await?;
    Ok(())
}

/// The kept file, if there is one.
pub(crate) async fn load() -> Result<Option<web_sys::File>, JsValue> {
    let c = cache().await?;
    let p: js_sys::Promise = call(&c, "match", &[KEY.into()])?.dyn_into()?;
    let response = JsFuture::from(p).await?;
    if response.is_undefined() || response.is_null() {
        return Ok(None);
    }
    let headers = get(&response, "headers");
    let name = call(&headers, "get", &["x-name".into()])?
        .as_string()
        .and_then(|n| js_sys::decode_uri_component(&n).ok())
        .map(String::from)
        .unwrap_or_else(|| "file".into());
    let kind = call(&headers, "get", &["content-type".into()])?
        .as_string()
        .unwrap_or_default();
    let b: js_sys::Promise = call(&response, "blob", &[])?.dyn_into()?;
    let blob = JsFuture::from(b).await?;
    let opts = Object::new();
    Reflect::set(&opts, &"type".into(), &kind.into())?;
    let parts = Array::of1(&blob);
    let args = Array::of3(&parts, &name.into(), &opts);
    let file = Reflect::construct(&global("File"), &args)?;
    Ok(Some(file.dyn_into()?))
}

/// Puts `file` into a file input, as if the user had picked it.
pub(crate) fn fill(input: &web_sys::HtmlInputElement, file: &web_sys::File) -> Result<(), JsValue> {
    let transfer = Reflect::construct(&global("DataTransfer"), &Array::new())?;
    call(&get(&transfer, "items"), "add", &[file.clone().into()])?;
    Reflect::set(input, &"files".into(), &get(&transfer, "files"))?;
    Ok(())
}

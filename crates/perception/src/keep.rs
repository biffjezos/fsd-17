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

/// One cache entry holds at most this much: Chrome refuses a single `Cache.put` of about 400 MB ("Unexpected internal error", with
/// 10 GB free; measured: 264 MB goes in, 400 MB does not), so a bigger file is kept as several parts.
const PART: usize = 32 << 20;

fn part_key(key: &str, i: usize) -> String {
    format!("{key}~{i}")
}

async fn put_one(c: &JsValue, key: &str, bytes: &[u8], headers: &Object) -> Result<(), JsValue> {
    let init = Object::new();
    Reflect::set(&init, &"headers".into(), headers)?;
    // a Blob of 4 MB pieces: the browser keeps it outside the page's memory (a stream body is refused by the cache)
    let parts = Array::new();
    for piece in bytes.chunks(4 << 20) {
        parts.push(&js_sys::Uint8Array::from(piece));
    }
    let blob = Reflect::construct(&global("Blob"), &Array::of1(&parts))?;
    drop(parts);
    let response = Reflect::construct(&global("Response"), &Array::of2(&blob, &init))?;
    let put: js_sys::Promise = call(c, "put", &[key.into(), response])?.dyn_into()?;
    JsFuture::from(put).await?;
    Ok(())
}

/// Removes an entry and its parts.
async fn delete_entry(c: &JsValue, url: &str) -> Result<(), JsValue> {
    let p: js_sys::Promise = call(c, "match", &[url.into()])?.dyn_into()?;
    let r = JsFuture::from(p).await?;
    let n = if r.is_undefined() || r.is_null() {
        0
    } else {
        call(&get(&r, "headers"), "get", &["x-parts".into()])
            .ok()
            .and_then(|v| v.as_string())
            .and_then(|v| v.parse().ok())
            .unwrap_or(0usize)
    };
    for i in 0..n {
        let p: js_sys::Promise = call(c, "delete", &[part_key(url, i).into()])?.dyn_into()?;
        JsFuture::from(p).await?;
    }
    let p: js_sys::Promise = call(c, "delete", &[url.into()])?.dyn_into()?;
    JsFuture::from(p).await?;
    Ok(())
}

/// Stores bytes (a trained model, a downloaded network) under `key` in the cache called `name`, with one short text `meta` next to them.
/// The browser's settings storage (about 5 MB for everything) is not the place for data: a full one makes every setting fail to save.
/// The bytes go in as Blobs of 4 MB pieces, so the page never holds a second whole copy of a 390 MB file; a file over `PART` is kept
/// as parts of at most `PART` under `key~0`, `key~1`, ... and `key` itself holds only the text, the length and the number of parts.
pub(crate) async fn put_bytes(
    name: &str,
    key: &str,
    bytes: &[u8],
    meta: &str,
) -> Result<(), JsValue> {
    let headers = Object::new();
    Reflect::set(&headers, &"x-meta".into(), &meta.into())?;
    Reflect::set(&headers, &"x-len".into(), &bytes.len().to_string().into())?;
    let c = cache_named(name).await?;
    // an older copy goes first, so parts of a different length never mix
    delete_entry(&c, key).await?;
    if bytes.len() <= PART {
        return put_one(&c, key, bytes, &headers).await;
    }
    let n = bytes.len().div_ceil(PART);
    let plain = Object::new();
    for (i, piece) in bytes.chunks(PART).enumerate() {
        // a breath between parts lets the browser free the last one's pieces
        crate::sleep(0).await;
        if let Err(e) = put_one(&c, &part_key(key, i), piece, &plain).await {
            for j in 0..=i {
                let _ = call(&c, "delete", &[part_key(key, j).into()]);
            }
            return Err(e);
        }
    }
    Reflect::set(&headers, &"x-parts".into(), &n.to_string().into())?;
    put_one(&c, key, &[], &headers).await
}

/// The bytes and the text stored by `put_bytes`, if there are any. Read piece by piece into one buffer (a 390 MB file is never in
/// JavaScript memory as a whole as well).
pub(crate) async fn get_bytes(name: &str, key: &str) -> Result<Option<(Vec<u8>, String)>, JsValue> {
    let c = cache_named(name).await?;
    let p: js_sys::Promise = call(&c, "match", &[key.into()])?.dyn_into()?;
    let response = JsFuture::from(p).await?;
    if response.is_undefined() || response.is_null() {
        return Ok(None);
    }
    let h = get(&response, "headers");
    let header = |n: &str| {
        call(&h, "get", &[n.into()])
            .ok()
            .and_then(|v| v.as_string())
    };
    let meta = header("x-meta").unwrap_or_default();
    let mut buf = Vec::with_capacity(header("x-len").and_then(|l| l.parse().ok()).unwrap_or(0));
    let n: usize = header("x-parts").and_then(|l| l.parse().ok()).unwrap_or(0);
    if n == 0 {
        read_into(&response, &mut buf).await?;
    }
    for i in 0..n {
        let p: js_sys::Promise = call(&c, "match", &[part_key(key, i).into()])?.dyn_into()?;
        let part = JsFuture::from(p).await?;
        if part.is_undefined() || part.is_null() {
            // a part is gone (storage cleaned by the browser): there is no file
            return Ok(None);
        }
        read_into(&part, &mut buf).await?;
    }
    Ok(Some((buf, meta)))
}

async fn read_into(response: &JsValue, buf: &mut Vec<u8>) -> Result<(), JsValue> {
    let reader = call(&get(response, "body"), "getReader", &[])?;
    loop {
        let p: js_sys::Promise = call(&reader, "read", &[])?.dyn_into()?;
        let chunk = JsFuture::from(p).await?;
        if get(&chunk, "done").as_bool().unwrap_or(true) {
            return Ok(());
        }
        let piece = js_sys::Uint8Array::new(&get(&chunk, "value"));
        let at = buf.len();
        buf.resize(at + piece.length() as usize, 0);
        piece.copy_to(&mut buf[at..]);
    }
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

fn is_quota(e: &JsValue) -> bool {
    let name = get(e, "name").as_string().unwrap_or_default();
    name == "QuotaExceededError" || crate::err_text(e).contains("uota")
}

/// The names (urls) kept in the cache `name`, oldest first.
async fn kept_names(name: &str) -> Result<Vec<String>, JsValue> {
    let c = cache_named(name).await?;
    let p: js_sys::Promise = call(&c, "keys", &[])?.dyn_into()?;
    let keys: Array = JsFuture::from(p).await?.dyn_into()?;
    Ok(keys
        .iter()
        .filter_map(|r| get(&r, "url").as_string())
        .collect())
}

/// What the browser says about its storage for this site: (used, allowed) in bytes.
async fn storage_numbers() -> Option<(f64, f64)> {
    let storage = get(&win().navigator().into(), "storage");
    if storage.is_undefined() {
        return None;
    }
    let p: js_sys::Promise = call(&storage, "estimate", &[]).ok()?.dyn_into().ok()?;
    let v = JsFuture::from(p).await.ok()?;
    Some((get(&v, "usage").as_f64()?, get(&v, "quota").as_f64()?))
}

/// What the browser says about its storage for this site: "<used> MB of <allowed> MB".
pub(crate) async fn quota_text() -> String {
    match storage_numbers().await {
        Some((u, q)) => format!("{:.0} MB used of {:.0} MB allowed", u / 1e6, q / 1e6),
        None => "the browser does not say how much room there is".into(),
    }
}

/// Like `put_bytes`, but a full storage makes room: the other files kept in the SAME cache (downloaded networks, which can be
/// fetched again) are removed one at a time, oldest first, until the new one fits. Each removal is reported through `said`.
/// Nothing else is touched (no settings, no trained models, no picked file, no app files). When even an empty cache is not enough
/// the error says how much room the browser gives.
pub(crate) async fn put_making_room(
    name: &str,
    key: &str,
    bytes: &[u8],
    meta: &str,
    said: &dyn Fn(String),
) -> Result<(), JsValue> {
    let mut first = match put_bytes(name, key, bytes, meta).await {
        Ok(()) => return Ok(()),
        Err(e) if is_quota(&e) => e,
        Err(e) => return Err(e),
    };
    // A "quota" error is only a lack of room when the browser's own numbers say so. With plenty of room left, removing other files
    // cannot help (Biff's phone: 4 MB used of 10,741 MB allowed, a 390 MB write refused after four networks had been thrown out in vain),
    // so nothing is removed and the error says what the browser reported.
    if let Some((used, allowed)) = storage_numbers().await {
        let (free, need) = (allowed - used, bytes.len() as f64);
        if free >= need {
            return Err(JsValue::from_str(&format!(
                "{}. Not kept: browser refused the write ({:.0} of {:.0} MB used, {:.0} MB free, file {:.0} MB). Nothing removed.",
                crate::err_text(&first),
                used / 1e6,
                allowed / 1e6,
                free / 1e6,
                need / 1e6
            )));
        }
    }
    let mut removed = Vec::new();
    loop {
        // the smallest kept file that is at least as big as the new one (it frees enough alone); else the biggest
        let c = cache_named(name).await?;
        let mut kept: Vec<(String, f64)> = Vec::new();
        for url in kept_names(name).await? {
            let last = url.rsplit('/').next().unwrap_or("");
            // parts belong to their entry (removed with it); the new file's own entry is not a candidate
            if last == key || last.contains('~') {
                continue;
            }
            let p: js_sys::Promise = call(&c, "match", &[url.clone().into()])?.dyn_into()?;
            let r = JsFuture::from(p).await?;
            if r.is_undefined() || r.is_null() {
                continue;
            }
            let len = call(&get(&r, "headers"), "get", &["x-len".into()])
                .ok()
                .and_then(|v| v.as_string())
                .and_then(|v| v.parse::<f64>().ok());
            let size = match len {
                Some(n) => n,
                None => {
                    let b: js_sys::Promise = call(&r, "blob", &[])?.dyn_into()?;
                    get(&JsFuture::from(b).await?, "size")
                        .as_f64()
                        .unwrap_or(0.0)
                }
            };
            kept.push((url, size));
        }
        let need = bytes.len() as f64;
        let pick = kept
            .iter()
            .filter(|(_, n)| *n >= need)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .or_else(|| kept.iter().max_by(|a, b| a.1.total_cmp(&b.1)));
        let Some((url, _)) = pick.cloned() else { break };
        delete_entry(&c, &url).await?;
        removed.push(url.rsplit('/').next().unwrap_or(&url).to_string());
        match put_bytes(name, key, bytes, meta).await {
            Ok(()) => {
                said(format!(
                    "Storage full: removed {} to keep {key} ({:.0} MB).",
                    removed.join(", "),
                    need / 1e6,
                ));
                return Ok(());
            }
            Err(e) if is_quota(&e) => first = e,
            Err(e) => return Err(e),
        }
    }
    let gone = if removed.is_empty() {
        String::new()
    } else {
        format!(
            " Removed to make room, without success: {}.",
            removed.join(", ")
        )
    };
    Err(JsValue::from_str(&format!(
        "{}. The browser allows this site {}, the file is {:.0} MB.{gone}",
        crate::err_text(&first),
        quota_text().await,
        bytes.len() as f64 / 1e6
    )))
}

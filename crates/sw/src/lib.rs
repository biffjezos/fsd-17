//! Service worker for FSD 17.
//!
//! 1. Cross-origin isolation. The multi-threaded CPU build needs `SharedArrayBuffer`, which a browser only gives to a page that is
//!    cross-origin isolated, which in turn needs two response headers that GitHub Pages cannot send. This worker fetches everything
//!    for the app and returns the same response with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy:
//!    credentialless` added (credentialless lets the OpenStreetMap tiles load without any header from their server).
//! 2. Start without a connection (Biff, 12 Dec 2026: "the app should start without a network connection, given that everything has been
//!    loaded into the browser"). Every successful answer for a file of the app's own origin is kept in the cache `fsd-shell`. The
//!    network is asked first, always: the copy is used ONLY when the request failed for want of a connection (a network error, not an
//!    HTTP error such as 404 or 500), and then the answer carries the header `x-fsd-served: cache`, which the page reads and shows.
//!    A file that was never fetched is not there: the request fails like before.
//!
//! The few lines of JavaScript that a service worker file has to be live in `web/sw.js`; everything that decides anything is here.

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::{future_to_promise, spawn_local, JsFuture};
use web_sys::{
    Cache, CacheQueryOptions, CacheStorage, ClientQueryOptions, Headers, Request, Response,
    ResponseInit, ServiceWorkerGlobalScope,
};

const CACHE: &str = "fsd-shell";
/// The header that tells the page an answer came from the kept copy.
const SERVED: &str = "x-fsd-served";

fn scope() -> ServiceWorkerGlobalScope {
    js_sys::global().unchecked_into()
}

/// The same response with the isolation headers (and `extra` when given).
fn rewrite(resp: &Response, extra: Option<(&str, &str)>) -> Result<Response, JsValue> {
    let headers = Headers::new_with_headers(&resp.headers())?;
    headers.set("Cross-Origin-Opener-Policy", "same-origin")?;
    headers.set("Cross-Origin-Embedder-Policy", "credentialless")?;
    headers.set("Cross-Origin-Resource-Policy", "same-origin")?;
    if let Some((k, v)) = extra {
        headers.set(k, v)?;
    }
    let init = ResponseInit::new();
    init.set_status(resp.status());
    init.set_status_text(&resp.status_text());
    init.set_headers(&headers);
    Response::new_with_opt_readable_stream_and_init(resp.body().as_ref(), &init)
}

async fn cache() -> Result<Cache, JsValue> {
    let storage: CacheStorage = scope().caches()?;
    Ok(JsFuture::from(storage.open(CACHE)).await?.unchecked_into())
}

/// Tells every open page of the app that something went wrong here (the page shows it; the worker has no screen).
async fn tell(text: String) {
    let clients = scope().clients();
    let opts = ClientQueryOptions::new();
    opts.set_include_uncontrolled(true);
    let Ok(list) = JsFuture::from(clients.match_all_with_options(&opts)).await else {
        return;
    };
    for c in js_sys::Array::from(&list).iter() {
        if let Some(c) = c.dyn_ref::<web_sys::Client>() {
            let _ = c.post_message(&JsValue::from_str(&text));
        }
    }
}

async fn store(request: Request, copy: Response) {
    let result = async {
        JsFuture::from(cache().await?.put_with_request(&request, &copy)).await?;
        Ok::<(), JsValue>(())
    }
    .await;
    if let Err(e) = result {
        let why = format!(
            "{}: {}",
            request.url(),
            e.as_string()
                .or_else(|| js_sys::Reflect::get(&e, &"message".into())
                    .ok()
                    .and_then(|m| m.as_string()))
                .unwrap_or_else(|| "unknown error".into())
        );
        tell(format!("fsd-cache-failed: the copy of {why} could not be kept for a start without a connection")).await;
    }
}

/// The kept copy of the request, when there is one.
async fn kept(request: &Request) -> Result<Option<Response>, JsValue> {
    let opts = CacheQueryOptions::new();
    opts.set_ignore_vary(true);
    let m = JsFuture::from(
        cache()
            .await?
            .match_with_request_and_options(request, &opts),
    )
    .await?;
    Ok(if m.is_undefined() || m.is_null() {
        None
    } else {
        Some(m.unchecked_into())
    })
}

/// Called from sw.js for every request; returns a promise of the response to give the page.
#[wasm_bindgen]
pub fn coi_fetch(request: Request) -> js_sys::Promise {
    future_to_promise(async move {
        let own =
            request.method() == "GET" && request.url().starts_with(&scope().location().origin());
        // Pages answers with max-age=600, so the browser's own cache would show a deploy up to ten minutes late: the server is asked every
        // time whether the file changed (a 304 costs nothing), which is what "the server is always asked first" means.
        let init = web_sys::RequestInit::new();
        init.set_cache(web_sys::RequestCache::NoCache);
        match JsFuture::from(scope().fetch_with_request_and_init(&request, &init)).await {
            Ok(r) => {
                let resp: Response = r.dyn_into()?;
                // an opaque response (status 0) cannot be rewritten; give it back unchanged
                if resp.status() == 0 {
                    return Ok(resp.into());
                }
                let out = rewrite(&resp, None)?;
                if own && out.status() == 200 {
                    spawn_local(store(request, out.clone()?));
                }
                Ok(out.into())
            }
            Err(e) => {
                // no connection (the request failed before any answer came): the copy kept from the last visit, said so in a header
                if own {
                    if let Some(c) = kept(&request).await? {
                        return Ok(rewrite(&c, Some((SERVED, "cache")))?.into());
                    }
                }
                Err(e)
            }
        }
    })
}

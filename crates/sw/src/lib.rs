//! Service worker for FSD 17.
//!
//! The multi-threaded CPU build needs `SharedArrayBuffer`, which a browser only gives to a page that is cross-origin isolated, which in
//! turn needs two response headers that GitHub Pages cannot send. This worker fetches everything for the app and returns the same
//! response with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` added (credentialless
//! lets the OpenStreetMap tiles load without any header from their server). The few lines of JavaScript that a service worker file
//! has to be live in `web/sw.js`; everything that decides anything is here.

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::{future_to_promise, JsFuture};
use web_sys::{Headers, Request, Response, ResponseInit, ServiceWorkerGlobalScope};

/// Called from sw.js for every request; returns a promise of the response to give the page.
#[wasm_bindgen]
pub fn coi_fetch(request: Request) -> js_sys::Promise {
    future_to_promise(async move {
        let scope: ServiceWorkerGlobalScope = js_sys::global().unchecked_into();
        let resp: Response = JsFuture::from(scope.fetch_with_request(&request))
            .await?
            .dyn_into()?;
        // an opaque response (status 0) cannot be rewritten; give it back unchanged
        if resp.status() == 0 {
            return Ok(resp.into());
        }
        let headers = Headers::new_with_headers(&resp.headers())?;
        headers.set("Cross-Origin-Opener-Policy", "same-origin")?;
        headers.set("Cross-Origin-Embedder-Policy", "credentialless")?;
        headers.set("Cross-Origin-Resource-Policy", "same-origin")?;
        let init = ResponseInit::new();
        init.set_status(resp.status());
        init.set_status_text(&resp.status_text());
        init.set_headers(&headers);
        Ok(Response::new_with_opt_readable_stream_and_init(resp.body().as_ref(), &init)?.into())
    })
}

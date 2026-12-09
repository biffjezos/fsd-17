//! "Tests to do" page: shows `TESTS.md` (the list of tests Biff has to run on his phone) with a tick-box per test,
//! remembered in the browser. The list text lives in the repository; this page only renders it.

use crate::util::*;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

const LIST: &str = include_str!("../../../TESTS.md");

fn store() -> Option<web_sys::Storage> {
    win().local_storage().ok().flatten()
}

fn make(tag: &str) -> web_sys::Element {
    doc().create_element(tag).expect("create element")
}

pub fn mount() {
    el::<web_sys::HtmlElement>("build")
        .set_text_content(Some(&format!("build {}", crate::app::BUILD)));
    let root = el::<web_sys::HtmlElement>("tl-list");
    let mut card: Option<web_sys::Element> = None;
    let mut ol: Option<web_sys::Element> = None;
    let mut done = 0;
    let mut total = 0;
    for line in LIST.lines() {
        let line = line.trim_end();
        if let Some(head) = line.strip_prefix("## ") {
            let c = make("section");
            let _ = c.set_attribute("class", "card");
            let id = head.split_whitespace().next().unwrap_or("T").to_string();
            let h = make("h2");
            let cb: web_sys::HtmlInputElement = make("input").dyn_into().expect("input");
            cb.set_type("checkbox");
            let key = format!("fsd17-test-{id}");
            let ticked = store()
                .and_then(|s| s.get_item(&key).ok().flatten())
                .as_deref()
                == Some("1");
            cb.set_checked(ticked);
            total += 1;
            if ticked {
                done += 1;
                let _ = c.set_attribute("class", "card done");
            }
            let c2 = c.clone();
            let cb2 = cb.clone();
            let change = Closure::<dyn FnMut()>::new(move || {
                let on = cb2.checked();
                if let Some(s) = store() {
                    let _ = s.set_item(&key, if on { "1" } else { "0" });
                }
                let _ = c2.set_attribute("class", if on { "card done" } else { "card" });
            });
            cb.set_onchange(Some(change.as_ref().unchecked_ref()));
            change.forget();
            let _ = h.append_child(&cb);
            let label = make("span");
            label.set_text_content(Some(&format!(" {head}")));
            let _ = h.append_child(&label);
            let _ = c.append_child(&h);
            let _ = root.append_child(&c);
            card = Some(c);
            ol = None;
        } else if let Some(c) = &card {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let numbered = t
                .split_once(". ")
                .is_some_and(|(n, _)| n.chars().all(|ch| ch.is_ascii_digit()) && !n.is_empty());
            if numbered {
                let list = ol.get_or_insert_with(|| {
                    let o = make("ol");
                    let _ = c.append_child(&o);
                    o
                });
                let li = make("li");
                li.set_text_content(t.split_once(". ").map(|x| x.1));
                let _ = list.append_child(&li);
            } else {
                ol = None;
                let p = make("p");
                if let Some((k, rest)) = t
                    .split_once(':')
                    .filter(|(k, _)| ["When", "Why", "Send"].contains(k))
                {
                    let b = make("b");
                    b.set_text_content(Some(&format!("{k}: ")));
                    let _ = p.append_child(&b);
                    let s = make("span");
                    s.set_text_content(Some(rest.trim()));
                    let _ = p.append_child(&s);
                } else {
                    p.set_text_content(Some(t));
                }
                let _ = c.append_child(&p);
            }
        }
    }
    el::<web_sys::HtmlElement>("tl-count").set_text_content(Some(&format!(
        "{done} of {total} done (ticked on this phone)"
    )));
}

//! Which network files this server has, and how more of them get here: fetched from their original source by the server itself, or put
//! there by the user (any ONNX depth network, named and checked by its sha256).
//!
//! Nothing here is automatic: a file comes only when the page asks for it (`POST /v1/models/fetch`, `PUT /v1/models/custom/<id>`), is checked
//! against its sha256 and is kept under its final name only when it matches. A failed fetch stays visible (`failed:<why>`) until the next
//! attempt; the server never quietly runs another network in place of a missing one.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The files of `models.txt`: name, sha256, source url, size in bytes.
#[derive(Debug, Clone)]
pub struct File {
    pub file: String,
    pub sha: String,
    pub url: String,
    pub bytes: u64,
}

pub fn manifest() -> Vec<File> {
    manifest_of(include_str!("../models.txt"))
}

fn manifest_of(text: &str) -> Vec<File> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Some(File {
                file: f.first()?.to_string(),
                sha: f.get(1)?.to_string(),
                url: f.get(2)?.to_string(),
                bytes: f.get(3)?.parse().ok()?,
            })
        })
        .collect()
}

/// What a catalogue entry is: a depth family of one scene, or the segmentation network.
#[derive(Debug, Clone)]
pub struct Net {
    /// `outdoor-large`, `segformer`
    pub id: String,
    pub weights: String,
    /// the graph files that go with it: `depth_outdoor_large_*.onnx`; None for the segmentation network, whose file is its own graph
    pub graphs: Option<String>,
    pub licence: &'static str,
}

pub fn nets() -> Vec<Net> {
    let mut v = Vec::new();
    for fam in ["small", "base", "large"] {
        for scene in ["outdoor", "indoor"] {
            v.push(Net {
                id: format!("{scene}-{fam}"),
                weights: format!("depth_anything_v2_metric_{scene}_{fam}.safetensors"),
                graphs: Some(format!("depth_{scene}_{fam}_")),
                licence: if fam == "small" {
                    "Apache-2.0"
                } else {
                    "CC-BY-NC-4.0"
                },
            });
        }
    }
    v.push(Net {
        id: "segformer".into(),
        weights: "segformer_cityscapes_b0.onnx".into(),
        graphs: None,
        licence: "other (Cityscapes weights)",
    });
    v
}

/// A custom network id: lower case letters, digits and underscore (a hyphen separates the parts of a network's name).
pub fn custom_id_ok(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 40
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// The most a custom network file may be (ONNX itself stops at 2 GB in one file).
pub const MAX_CUSTOM: u64 = 2_000_000_000;

#[derive(Debug, Clone)]
enum Job {
    Running,
    Failed(String),
}

pub struct Catalogue {
    files: Vec<File>,
    dir: PathBuf,
    graphs: PathBuf,
    jobs: Mutex<HashMap<String, Job>>,
}

fn json_str(s: &str) -> String {
    crate::http::json_str(s)
}

fn size_of(p: &Path) -> Option<u64> {
    std::fs::metadata(p).ok().map(|m| m.len())
}

/// `518` out of `depth_outdoor_large_518.onnx` for the prefix `depth_outdoor_large_`
fn graph_sizes(dir: &Path, prefix: &str) -> Vec<u32> {
    let mut v: Vec<u32> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.strip_prefix(prefix)?.strip_suffix(".onnx")?.parse().ok()
        })
        .collect();
    v.sort_unstable();
    v
}

impl Catalogue {
    pub fn new(dir: PathBuf) -> Arc<Self> {
        let graphs: PathBuf = std::env::var("FSD_GRAPHS")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "/opt/fsd/graphs".into())
            .into();
        Self::with(dir, graphs, manifest())
    }

    /// A catalogue over its own list of files (the tests point it at local files).
    pub fn with(dir: PathBuf, graphs: PathBuf, files: Vec<File>) -> Arc<Self> {
        Arc::new(Self {
            files,
            dir,
            graphs,
            jobs: Mutex::new(HashMap::new()),
        })
    }

    /// The list for `GET /v1/models`, as JSON.
    pub fn json(&self) -> String {
        let files = &self.files;
        let jobs = self.jobs.lock().unwrap().clone();
        let mut items = Vec::new();
        for n in nets() {
            let Some(f) = files.iter().find(|f| f.file == n.weights) else {
                continue;
            };
            let have = size_of(&self.dir.join(&n.weights));
            let part = size_of(&self.dir.join(format!("{}.part", n.weights)));
            let sizes = n
                .graphs
                .as_ref()
                .map(|p| graph_sizes(&self.dir, p))
                .unwrap_or_default();
            let ready = have == Some(f.bytes) && (n.graphs.is_none() || !sizes.is_empty());
            let state = match jobs.get(&n.id) {
                Some(Job::Running) => "downloading".to_string(),
                Some(Job::Failed(e)) => format!("failed: {e}"),
                None if ready => "ready".to_string(),
                None => "missing".to_string(),
            };
            items.push(format!(
                "{{\"id\":{},\"kind\":{},\"state\":{},\"bytes\":{},\"have\":{},\"sizes\":[{}],\"licence\":{},\"file\":{}}}",
                json_str(&n.id),
                json_str(if n.graphs.is_some() { "depth" } else { "segmentation" }),
                json_str(&state),
                f.bytes,
                if ready { f.bytes } else { part.or(have).unwrap_or(0) },
                sizes.iter().map(u32::to_string).collect::<Vec<_>>().join(","),
                json_str(n.licence),
                json_str(&n.weights)
            ));
        }
        let mut custom: Vec<String> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                let id = n
                    .strip_prefix("custom_")?
                    .strip_suffix(".onnx")?
                    .to_string();
                custom_id_ok(&id).then(|| {
                    format!(
                        "{{\"id\":{},\"bytes\":{}}}",
                        json_str(&id),
                        e.metadata().map(|m| m.len()).unwrap_or(0)
                    )
                })
            })
            .collect();
        custom.sort();
        format!(
            "{{\"nets\":[{}],\"custom\":[{}]}}",
            items.join(","),
            custom.join(",")
        )
    }

    /// Starts fetching the network `id` from its original source. Err = the request is wrong (unknown id, already running).
    pub fn fetch(self: &Arc<Self>, id: &str) -> Result<(), String> {
        let net = nets()
            .into_iter()
            .find(|n| n.id == id)
            .ok_or_else(|| format!("'{id}' is not a network of this server"))?;
        let file = self
            .files
            .iter()
            .find(|f| f.file == net.weights)
            .cloned()
            .ok_or_else(|| format!("{} is not in models.txt", net.weights))?;
        {
            let mut jobs = self.jobs.lock().unwrap();
            if matches!(jobs.get(id), Some(Job::Running)) {
                return Err(format!("{id} is being fetched already"));
            }
            jobs.insert(id.to_string(), Job::Running);
        }
        let me = self.clone();
        let id = id.to_string();
        tokio::spawn(async move {
            let r = me.fetch_now(&net, &file).await;
            let mut jobs = me.jobs.lock().unwrap();
            match r {
                Ok(()) => jobs.remove(&id),
                Err(e) => jobs.insert(id, Job::Failed(e)),
            };
        });
        Ok(())
    }

    async fn fetch_now(&self, net: &Net, file: &File) -> Result<(), String> {
        if let Some(prefix) = &net.graphs {
            // the graph files come with the image (web/models); the weights are the big part that is fetched
            let mut copied = 0;
            for e in std::fs::read_dir(&self.graphs)
                .map_err(|e| format!("no graph files in {}: {e}", self.graphs.display()))?
                .flatten()
            {
                let n = e.file_name().to_string_lossy().into_owned();
                if n.starts_with(prefix.as_str()) && n.ends_with(".onnx") {
                    std::fs::copy(e.path(), self.dir.join(&n)).map_err(|e| format!("{n}: {e}"))?;
                    copied += 1;
                }
            }
            if copied == 0 {
                return Err(format!(
                    "this server's image has no graph files {prefix}*.onnx"
                ));
            }
        }
        let target = self.dir.join(&file.file);
        if sha_of(&target).await.as_deref() == Ok(file.sha.as_str()) {
            return Ok(());
        }
        let part = self.dir.join(format!("{}.part", file.file));
        let _ = std::fs::remove_file(&part);
        let out = tokio::process::Command::new("curl")
            .args(["-fL", "--retry", "3", "--retry-delay", "5", "-o"])
            .arg(&part)
            .arg(&file.url)
            .output()
            .await
            .map_err(|e| format!("curl could not start: {e}"))?;
        if !out.status.success() {
            let _ = std::fs::remove_file(&part);
            return Err(format!(
                "the download from {} failed ({}): {}",
                host(&file.url),
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let got = sha_of(&part).await?;
        if got != file.sha {
            let _ = std::fs::remove_file(&part);
            return Err(format!(
                "sha256 is {}, expected {}",
                &got[..12],
                &file.sha[..12]
            ));
        }
        std::fs::rename(&part, &target).map_err(|e| format!("{}: {e}", file.file))
    }

    /// Where a custom network is kept.
    pub fn custom_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("custom_{id}.onnx"))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

fn host(url: &str) -> &str {
    url.split('/').nth(2).unwrap_or(url)
}

/// sha256 of a file, read in 8 MB steps on a blocking thread.
pub async fn sha_of(p: &Path) -> Result<String, String> {
    let p = p.to_path_buf();
    tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let mut f = std::fs::File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut h = birdseye_core::sha256::Sha256::new();
        let mut buf = vec![0u8; 8 << 20];
        loop {
            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                return Ok(h.finish_hex());
            }
            h.update(&buf[..n]);
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_manifest_lists_every_depth_family_with_size_and_checksum() {
        let m = manifest();
        for n in nets() {
            let f = m
                .iter()
                .find(|f| f.file == n.weights)
                .unwrap_or_else(|| panic!("{} is not in models.txt", n.weights));
            assert_eq!(f.sha.len(), 64, "{}", f.file);
            assert!(f.url.starts_with("https://huggingface.co/"), "{}", f.file);
            assert!(f.bytes > 1_000_000, "{}", f.file);
        }
        let large = m
            .iter()
            .find(|f| f.file.ends_with("outdoor_large.safetensors"))
            .unwrap();
        assert_eq!(large.bytes, 1_341_322_868);
    }

    #[test]
    fn custom_names_are_safe() {
        assert!(custom_id_ok("my_net_2"));
        for bad in ["", "a-b", "A", "../x", "a/b", "a b", &"x".repeat(41)] {
            assert!(!custom_id_ok(bad), "{bad}");
        }
    }
}

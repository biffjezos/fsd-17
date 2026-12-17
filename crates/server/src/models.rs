//! The networks the server can run, named the way the page names them, and where their files are.
//!
//! The files are NOT downloaded by the server: `scripts/fetch-models.sh` puts them in `FSD_MODELS` (graph files from this repository,
//! weights from the original source with their sha256 checked), so a missing file is an error that says which file and how to get it.
use crate::backend::NetSpec;
use std::path::Path;

/// A depth network: scene, family and the side of its square input.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Depth {
    pub scene: String,
    pub family: String,
    pub size: usize,
}

/// A segmentation input: height x width (the network takes any size that 32 divides).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Seg {
    pub h: usize,
    pub w: usize,
}

impl Depth {
    /// `outdoor-small-266`, `indoor-base-518`, `outdoor-large-518`, and a network the user put there, `custom-<id>-<size>`
    pub fn parse(s: &str) -> Result<Self, String> {
        let p: Vec<&str> = s.split('-').collect();
        let size = p.get(2).and_then(|v| v.parse::<usize>().ok());
        let size_ok = |n: usize| (28..=1036).contains(&n) && n.is_multiple_of(14);
        match (p.as_slice(), size) {
            ([scene @ ("outdoor" | "indoor"), family @ ("small" | "base" | "large"), _], Some(size)) if size_ok(size) => {
                Ok(Self {
                    scene: (*scene).into(),
                    family: (*family).into(),
                    size,
                })
            }
            (["custom", id, _], Some(size)) if crate::catalogue::custom_id_ok(id) && (28..=4096).contains(&size) => {
                Ok(Self {
                    scene: "custom".into(),
                    family: (*id).into(),
                    size,
                })
            }
            _ => Err(format!(
                "depth '{s}' is not <outdoor|indoor>-<small|base|large>-<size, a multiple of 14>, for example outdoor-small-266, or custom-<id>-<size>"
            )),
        }
    }
    pub fn is_custom(&self) -> bool {
        self.scene == "custom"
    }
    pub fn key(&self) -> String {
        format!("depth-{}-{}-{}", self.scene, self.family, self.size)
    }
    pub fn graph_file(&self) -> String {
        if self.is_custom() {
            format!("custom_{}.onnx", self.family)
        } else {
            format!("depth_{}_{}_{}.onnx", self.scene, self.family, self.size)
        }
    }
    pub fn weights_file(&self) -> String {
        format!(
            "depth_anything_v2_metric_{}_{}.safetensors",
            self.scene, self.family
        )
    }
}

impl Seg {
    /// `384x768` (height x width)
    pub fn parse(s: &str) -> Result<Self, String> {
        let bad = || {
            format!("segmentation '{s}' is not <height>x<width>, both multiples of 32, for example 192x384")
        };
        let (h, w) = s.split_once('x').ok_or_else(bad)?;
        let (h, w) = (
            h.parse::<usize>().map_err(|_| bad())?,
            w.parse::<usize>().map_err(|_| bad())?,
        );
        if h % 32 != 0 || w % 32 != 0 || !(32..=2048).contains(&h) || !(32..=2048).contains(&w) {
            return Err(bad());
        }
        Ok(Self { h, w })
    }
    pub fn key(&self) -> String {
        format!("seg-{}x{}", self.h, self.w)
    }
    pub const GRAPH_FILE: &'static str = "segformer_cityscapes_b0.onnx";
}

fn read(dir: &Path, file: &str) -> Result<Vec<u8>, String> {
    std::fs::read(dir.join(file)).map_err(|e| format!("Server lacks {file}: {e}", file = file))
}

pub fn depth_spec(dir: &Path, d: &Depth) -> Result<NetSpec, String> {
    Ok(NetSpec {
        key: d.key(),
        graph: read(dir, &d.graph_file())?,
        // a custom network is one ONNX file with its weights inside
        weights: if d.is_custom() {
            None
        } else {
            Some(read(dir, &d.weights_file())?)
        },
        input_shape: vec![1, 3, d.size, d.size],
    })
}

pub fn seg_spec(dir: &Path, s: Seg) -> Result<NetSpec, String> {
    Ok(NetSpec {
        key: s.key(),
        graph: read(dir, Seg::GRAPH_FILE)?,
        weights: None,
        input_shape: vec![1, 3, s.h, s.w],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        let d = Depth::parse("outdoor-small-266").unwrap();
        assert_eq!(d.graph_file(), "depth_outdoor_small_266.onnx");
        assert_eq!(
            d.weights_file(),
            "depth_anything_v2_metric_outdoor_small.safetensors"
        );
        let l = Depth::parse("outdoor-large-518").unwrap();
        assert_eq!(l.graph_file(), "depth_outdoor_large_518.onnx");
        assert_eq!(
            l.weights_file(),
            "depth_anything_v2_metric_outdoor_large.safetensors"
        );
        let c = Depth::parse("custom-my_net-308").unwrap();
        assert!(c.is_custom());
        assert_eq!(c.graph_file(), "custom_my_net.onnx");
        assert_eq!(c.key(), "depth-custom-my_net-308");
        assert!(Depth::parse("custom-My-308").is_err());
        assert!(Depth::parse("custom-../x-308").is_err());
        assert!(Depth::parse("outdoor-huge-518").is_err());
        assert!(Depth::parse("outdoor-small-265").is_err());
        assert!(Depth::parse("outdoor-small").is_err());
        assert_eq!(Seg::parse("192x384").unwrap(), Seg { h: 192, w: 384 });
        assert!(Seg::parse("190x384").is_err());
        assert!(Seg::parse("192").is_err());
        assert!(Seg::parse("../x384").is_err());
    }
}

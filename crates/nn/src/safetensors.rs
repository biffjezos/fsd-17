//! A reader for the `.safetensors` file format (the weights of a published checkpoint): eight bytes with the length of a JSON header, the
//! header (name -> dtype, shape, byte range), then the raw tensors. No dependencies: the header is a small JSON subset read by hand.
use crate::onnx::f16_to_f32;
use crate::tensor::Tensor;
use std::collections::HashMap;

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    range: (usize, usize),
}

pub struct Safetensors<'a> {
    data: &'a [u8],
    tensors: HashMap<String, Entry>,
}

enum Json {
    Obj(Vec<(String, Json)>),
    Arr(Vec<Json>),
    Str(String),
    Num(f64),
    Other,
}

struct P<'a> {
    b: &'a [u8],
    at: usize,
}

impl P<'_> {
    fn ws(&mut self) {
        while self.at < self.b.len() && self.b[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }
    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.b.get(self.at) == Some(&c) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!(
                "the header is not valid JSON (expected '{}' at byte {})",
                c as char, self.at
            ))
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let mut out = Vec::new();
        loop {
            let c = *self
                .b
                .get(self.at)
                .ok_or("the header ends inside a string")?;
            self.at += 1;
            match c {
                b'"' => {
                    return String::from_utf8(out)
                        .map_err(|_| "the header is not UTF-8".to_string())
                }
                b'\\' => {
                    let e = *self
                        .b
                        .get(self.at)
                        .ok_or("the header ends inside a string")?;
                    self.at += 1;
                    out.push(match e {
                        b'n' => b'\n',
                        b't' => b'\t',
                        b'u' => {
                            // the headers of real files use plain ASCII names; an escaped code point is kept as '?'
                            self.at += 4;
                            b'?'
                        }
                        other => other,
                    });
                }
                other => out.push(other),
            }
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.b.get(self.at).ok_or("the header ends too early")? {
            b'{' => {
                self.at += 1;
                let mut v = vec![];
                loop {
                    self.ws();
                    if self.b.get(self.at) == Some(&b'}') {
                        self.at += 1;
                        return Ok(Json::Obj(v));
                    }
                    if !v.is_empty() {
                        self.eat(b',')?;
                    }
                    let k = self.string()?;
                    self.eat(b':')?;
                    v.push((k, self.value()?));
                }
            }
            b'[' => {
                self.at += 1;
                let mut v = vec![];
                loop {
                    self.ws();
                    if self.b.get(self.at) == Some(&b']') {
                        self.at += 1;
                        return Ok(Json::Arr(v));
                    }
                    if !v.is_empty() {
                        self.eat(b',')?;
                    }
                    v.push(self.value()?);
                }
            }
            b'"' => Ok(Json::Str(self.string()?)),
            _ => {
                let s = self.at;
                while self.at < self.b.len() && !b",]} \n\r\t".contains(&self.b[self.at]) {
                    self.at += 1;
                }
                let t = std::str::from_utf8(&self.b[s..self.at]).unwrap_or("");
                Ok(t.parse::<f64>().map(Json::Num).unwrap_or(Json::Other))
            }
        }
    }
}

impl<'a> Safetensors<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, String> {
        let n = u64::from_le_bytes(
            data.get(..8)
                .ok_or("the file is shorter than its header length")?
                .try_into()
                .map_err(|_| "bad header length")?,
        ) as usize;
        let head = data
            .get(8..8 + n)
            .ok_or("the file ends inside its header")?;
        let Json::Obj(top) = (P { b: head, at: 0 }).value()? else {
            return Err("the header is not a JSON object".into());
        };
        let base = 8 + n;
        let mut tensors = HashMap::new();
        for (name, v) in top {
            if name == "__metadata__" {
                continue;
            }
            let Json::Obj(fields) = v else {
                return Err(format!("tensor {name}: not an object"));
            };
            let (mut dtype, mut shape, mut range) = (String::new(), vec![], (0, 0));
            for (k, v) in fields {
                match (k.as_str(), v) {
                    ("dtype", Json::Str(s)) => dtype = s,
                    ("shape", Json::Arr(a)) => {
                        shape = a
                            .iter()
                            .map(|x| if let Json::Num(n) = x { *n as usize } else { 0 })
                            .collect()
                    }
                    ("data_offsets", Json::Arr(a)) if a.len() == 2 => {
                        let g = |i: usize| {
                            if let Json::Num(n) = a[i] {
                                n as usize
                            } else {
                                0
                            }
                        };
                        range = (base + g(0), base + g(1));
                    }
                    _ => {}
                }
            }
            if range.1 > data.len() || range.0 > range.1 {
                return Err(format!("tensor {name}: its bytes lie outside the file"));
            }
            tensors.insert(
                name,
                Entry {
                    dtype,
                    shape,
                    range,
                },
            );
        }
        Ok(Self { data, tensors })
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// The tensor `key` as float32 (float32, float16 and bfloat16 files are read), transposed when `transpose` and two-dimensional.
    pub fn tensor(&self, key: &str, transpose: bool) -> Result<Tensor, String> {
        let e = self
            .tensors
            .get(key)
            .ok_or_else(|| format!("the weights file has no tensor {key}"))?;
        let raw = &self.data[e.range.0..e.range.1];
        let n: usize = e.shape.iter().product();
        let floats: Vec<f32> = match e.dtype.as_str() {
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect(),
            other => return Err(format!("tensor {key}: dtype {other} is not supported")),
        };
        if floats.len() != n {
            return Err(format!(
                "tensor {key}: {} values for shape {:?}",
                floats.len(),
                e.shape
            ));
        }
        if !transpose {
            return Ok(Tensor::float(e.shape.clone(), floats));
        }
        if e.shape.len() != 2 {
            return Err(format!(
                "tensor {key}: only a two-dimensional tensor can be transposed"
            ));
        }
        let (r, c) = (e.shape[0], e.shape[1]);
        let mut t = vec![0f32; n];
        for i in 0..r {
            for j in 0..c {
                t[j * r + i] = floats[i * c + j];
            }
        }
        Ok(Tensor::float(vec![c, r], t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, body: &[u8]) -> Vec<u8> {
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(header.as_bytes());
        v.extend_from_slice(body);
        v
    }

    #[test]
    fn reads_float_and_half_tensors_and_transposes() {
        let mut body = vec![];
        for x in [1f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            body.extend_from_slice(&x.to_le_bytes());
        }
        body.extend_from_slice(&0x3c00u16.to_le_bytes()); // 1.0 as half
        let h = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"b":{"dtype":"F16","shape":[1],"data_offsets":[24,26]}}"#;
        let f = file(h, &body);
        let s = Safetensors::parse(&f).unwrap();
        assert_eq!(s.len(), 2);
        let a = s.tensor("a", false).unwrap();
        assert_eq!(a.shape, vec![2, 3]);
        let t = s.tensor("a", true).unwrap();
        assert_eq!(t.shape, vec![3, 2]);
        assert_eq!(t.f().unwrap(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(s.tensor("b", false).unwrap().f().unwrap(), &[1.0]);
        assert!(s.tensor("missing", false).is_err());
        assert!(Safetensors::parse(&f[..30]).is_err());
    }
}

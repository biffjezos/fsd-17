//! A reader for the part of the ONNX file format (protocol buffers) that the app's networks use: the graph, its nodes with attributes,
//! and the initializers (weights, in float32, float16 or int64). No protobuf library: the wire format is a few dozen lines.
use crate::tensor::Tensor;
use std::collections::HashMap;

/// One operator of the graph.
#[derive(Debug, Clone)]
pub struct Node {
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, Attr>,
}

#[derive(Debug, Clone)]
pub enum Attr {
    Int(i64),
    Float(f32),
    Str(String),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
    Tensor(Tensor),
}

/// The graph of a model: nodes in execution order, the stored tensors, and the names of its inputs and outputs.
#[derive(Debug, Default)]
pub struct Model {
    pub nodes: Vec<Node>,
    pub initializers: HashMap<String, Tensor>,
    /// graph inputs that are not initializers: name and dimensions (0 = free)
    pub inputs: Vec<(String, Vec<usize>)>,
    pub outputs: Vec<String>,
    /// the model's metadata_props (key, value)
    pub metadata: HashMap<String, String>,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, at: 0 }
    }
    fn done(&self) -> bool {
        self.at >= self.b.len()
    }
    fn varint(&mut self) -> Result<u64, String> {
        let (mut v, mut shift) = (0u64, 0);
        loop {
            let byte = *self.b.get(self.at).ok_or("the file ends inside a number")?;
            self.at += 1;
            v |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
            if shift > 63 {
                return Err("a number is too long".into());
            }
        }
    }
    /// The next field: its number and its content.
    fn field(&mut self) -> Result<(u32, Value<'a>), String> {
        let key = self.varint()?;
        let num = (key >> 3) as u32;
        let v = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => {
                let s = self.take(8)?;
                Value::Fixed64(u64::from_le_bytes(s.try_into().map_err(|_| "short")?))
            }
            2 => {
                let n = self.varint()? as usize;
                Value::Bytes(self.take(n)?)
            }
            5 => {
                let s = self.take(4)?;
                Value::Fixed32(u32::from_le_bytes(s.try_into().map_err(|_| "short")?))
            }
            w => return Err(format!("unsupported wire type {w}")),
        };
        Ok((num, v))
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self
            .b
            .get(self.at..self.at + n)
            .ok_or("the file ends inside a field")?;
        self.at += n;
        Ok(s)
    }
}

enum Value<'a> {
    Varint(u64),
    Fixed64(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
}

impl<'a> Value<'a> {
    fn bytes(&self) -> Result<&'a [u8], String> {
        match self {
            Value::Bytes(b) => Ok(b),
            _ => Err("a field is not a block of bytes".into()),
        }
    }
    fn text(&self) -> Result<String, String> {
        Ok(String::from_utf8_lossy(self.bytes()?).into_owned())
    }
    fn int(&self) -> i64 {
        match self {
            Value::Varint(v) => *v as i64,
            Value::Fixed64(v) => *v as i64,
            Value::Fixed32(v) => i64::from(*v),
            Value::Bytes(_) => 0,
        }
    }
}

/// Repeated numbers are stored either one field each or packed in one block.
fn push_ints(out: &mut Vec<i64>, v: &Value) -> Result<(), String> {
    match v {
        Value::Bytes(b) => {
            let mut r = Reader::new(b);
            while !r.done() {
                out.push(r.varint()? as i64);
            }
        }
        other => out.push(other.int()),
    }
    Ok(())
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = (
        u32::from(h >> 15),
        u32::from((h >> 10) & 0x1f),
        u32::from(h & 0x3ff),
    );
    let bits = match (e, m) {
        (0, 0) => s << 31,
        (0, _) => {
            // a subnormal half is a normal float
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s << 31 | (e2 as u32) << 23 | (m2 & 0x3ff) << 13
        }
        (31, 0) => s << 31 | 0x7f80_0000,
        (31, _) => s << 31 | 0x7fc0_0000,
        _ => s << 31 | (e + 127 - 15) << 23 | m << 13,
    };
    f32::from_bits(bits)
}

fn tensor(b: &[u8]) -> Result<(String, Tensor), String> {
    let mut r = Reader::new(b);
    let (mut dims, mut dtype, mut name) = (Vec::<i64>::new(), 1i64, String::new());
    let (mut raw, mut floats, mut ints): (&[u8], Vec<f32>, Vec<i64>) = (&[], vec![], vec![]);
    while !r.done() {
        let (n, v) = r.field()?;
        match n {
            1 => push_ints(&mut dims, &v)?,
            2 => dtype = v.int(),
            4 => match &v {
                Value::Bytes(p) => {
                    floats.extend(p.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)))
                }
                Value::Fixed32(x) => floats.push(f32::from_bits(*x)),
                _ => {}
            },
            5 | 7 => push_ints(&mut ints, &v)?,
            8 => name = v.text()?,
            9 => raw = v.bytes()?,
            _ => {}
        }
    }
    let shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
    let n: usize = shape.iter().product();
    let t = match dtype {
        1 => {
            let data = if raw.is_empty() {
                floats
            } else {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
            Tensor::float(shape, data)
        }
        10 => {
            let data = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect();
            Tensor::float(shape, data)
        }
        7 => {
            let data = if raw.is_empty() {
                ints
            } else {
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect()
            };
            Tensor::int(shape, data)
        }
        6 => {
            let data = if raw.is_empty() {
                ints
            } else {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i64::from(i32::from_le_bytes(*c)))
                    .collect()
            };
            Tensor::int(shape, data)
        }
        d => return Err(format!("tensor {name}: data type {d} is not supported")),
    };
    if t.len() != n {
        return Err(format!(
            "tensor {name}: {} values for shape of {n}",
            t.len()
        ));
    }
    Ok((name, t))
}

fn attribute(b: &[u8]) -> Result<(String, Attr), String> {
    let mut r = Reader::new(b);
    let mut name = String::new();
    let (mut i, mut f, mut s, mut t) = (0i64, 0f32, String::new(), None);
    let (mut ints, mut floats) = (vec![], vec![]);
    let mut kind = 0i64;
    while !r.done() {
        let (n, v) = r.field()?;
        match n {
            1 => name = v.text()?,
            2 => f = f32::from_bits(v.int() as u32),
            3 => i = v.int(),
            4 => s = v.text()?,
            5 => t = Some(tensor(v.bytes()?)?.1),
            7 => match &v {
                Value::Bytes(p) => {
                    floats.extend(p.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)))
                }
                Value::Fixed32(x) => floats.push(f32::from_bits(*x)),
                _ => {}
            },
            8 => push_ints(&mut ints, &v)?,
            20 => kind = v.int(),
            _ => {}
        }
    }
    let a = match kind {
        1 => Attr::Float(f),
        2 => Attr::Int(i),
        3 => Attr::Str(s),
        4 => Attr::Tensor(t.ok_or("a tensor attribute without a tensor")?),
        6 => Attr::Floats(floats),
        7 => Attr::Ints(ints),
        k => return Err(format!("attribute {name}: type {k} is not supported")),
    };
    Ok((name, a))
}

fn node(b: &[u8]) -> Result<Node, String> {
    let mut r = Reader::new(b);
    let mut n = Node {
        op: String::new(),
        inputs: vec![],
        outputs: vec![],
        attrs: HashMap::new(),
    };
    while !r.done() {
        let (num, v) = r.field()?;
        match num {
            1 => n.inputs.push(v.text()?),
            2 => n.outputs.push(v.text()?),
            4 => n.op = v.text()?,
            5 => {
                let (k, a) = attribute(v.bytes()?)?;
                n.attrs.insert(k, a);
            }
            _ => {}
        }
    }
    Ok(n)
}

fn value_info(b: &[u8]) -> Result<(String, Vec<usize>), String> {
    let mut r = Reader::new(b);
    let (mut name, mut dims) = (String::new(), vec![]);
    while !r.done() {
        let (n, v) = r.field()?;
        match n {
            1 => name = v.text()?,
            // TypeProto { tensor_type = 1 { elem_type = 1, shape = 2 { dim = 1 { dim_value = 1, dim_param = 2 } } } }
            2 => {
                let mut t = Reader::new(v.bytes()?);
                while !t.done() {
                    let (n, v) = t.field()?;
                    if n != 1 {
                        continue;
                    }
                    let mut tt = Reader::new(v.bytes()?);
                    while !tt.done() {
                        let (n, v) = tt.field()?;
                        if n != 2 {
                            continue;
                        }
                        let mut sh = Reader::new(v.bytes()?);
                        while !sh.done() {
                            let (n, v) = sh.field()?;
                            if n != 1 {
                                continue;
                            }
                            let mut d = Reader::new(v.bytes()?);
                            let mut size = 0usize;
                            while !d.done() {
                                let (n, v) = d.field()?;
                                if n == 1 {
                                    size = v.int() as usize;
                                }
                            }
                            dims.push(size);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok((name, dims))
}

impl Model {
    /// Reads a model from the bytes of an `.onnx` file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        let mut graph: Option<&[u8]> = None;
        let mut meta = HashMap::new();
        while !r.done() {
            let (n, v) = r.field()?;
            match n {
                7 => graph = Some(v.bytes()?),
                // metadata_props: StringStringEntryProto { key = 1, value = 2 }
                14 => {
                    let mut e = Reader::new(v.bytes()?);
                    let (mut k, mut val) = (String::new(), String::new());
                    while !e.done() {
                        let (n, v) = e.field()?;
                        match n {
                            1 => k = v.text()?,
                            2 => val = v.text()?,
                            _ => {}
                        }
                    }
                    meta.insert(k, val);
                }
                _ => {}
            }
        }
        let mut g = Reader::new(graph.ok_or("the file has no graph")?);
        let mut m = Model {
            metadata: meta,
            ..Model::default()
        };
        let mut inputs = vec![];
        while !g.done() {
            let (n, v) = g.field()?;
            match n {
                1 => m.nodes.push(node(v.bytes()?)?),
                5 => {
                    let (name, t) = tensor(v.bytes()?)?;
                    m.initializers.insert(name, t);
                }
                11 => inputs.push(value_info(v.bytes()?)?),
                12 => m.outputs.push(value_info(v.bytes()?)?.0),
                _ => {}
            }
        }
        m.inputs = inputs
            .into_iter()
            .filter(|(n, _)| !m.initializers.contains_key(n))
            .collect();
        Ok(m)
    }

    /// A graph file and, when the graph says it needs one (`fsd.weights`), the checkpoint that holds its weights.
    pub fn from_parts(graph: &[u8], weights: Option<&[u8]>) -> Result<Self, String> {
        let mut m = Self::from_bytes(graph)?;
        match (m.weights_name().map(str::to_string), weights) {
            (Some(_), Some(w)) => {
                m.link_weights(&crate::safetensors::Safetensors::parse(w)?)?;
            }
            (Some(n), None) => {
                return Err(format!(
                    "the graph needs the weights file {n}, none was given"
                ))
            }
            (None, _) => {}
        }
        Ok(m)
    }

    /// The name of the weights file this graph needs (`fsd.weights`), when its weights are not stored inside it.
    pub fn weights_name(&self) -> Option<&str> {
        self.metadata.get("fsd.weights").map(String::as_str)
    }

    /// Fills the tensors a graph file leaves out from a published checkpoint. `fsd.map` has one line per tensor:
    /// `graph name <TAB> checkpoint key <TAB> T` where T = 1 means the graph holds the checkpoint tensor transposed.
    pub fn link_weights(&mut self, st: &crate::safetensors::Safetensors) -> Result<usize, String> {
        let map = self
            .metadata
            .get("fsd.map")
            .ok_or("this graph has no fsd.map: it does not take weights from a checkpoint")?
            .clone();
        let mut n = 0;
        for line in map.lines().filter(|l| !l.trim().is_empty()) {
            let mut p = line.split('\t');
            let (name, key, t) = (
                p.next().unwrap_or(""),
                p.next().unwrap_or(""),
                p.next().unwrap_or("0"),
            );
            if name.is_empty() || key.is_empty() {
                return Err(format!("fsd.map: a line is not 'name, key, T': {line}"));
            }
            self.initializers
                .insert(name.to_string(), st.tensor(key, t.trim() == "1")?);
            n += 1;
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_convert() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    }

    #[test]
    fn varints() {
        let mut r = Reader::new(&[0xac, 0x02, 0x01]);
        assert_eq!(r.varint().unwrap(), 300);
        assert_eq!(r.varint().unwrap(), 1);
        assert!(r.varint().is_err());
    }
}

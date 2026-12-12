//! A graph file of this app (weights left out, named in its metadata) plus its checkpoint -> one ordinary `.onnx` file that any
//! ONNX runtime can read.
//!
//! The graph file is already a protobuf `ModelProto`. A protobuf message that is followed by another message of the same type is
//! merged with it (repeated fields are joined), so the weights are appended as a second `graph` field holding only `initializer`
//! entries: nothing of the graph file is read back out or written again.
use fsd_nn::onnx::Model;

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn field(num: u64, wire: u64, out: &mut Vec<u8>) {
    varint((num << 3) | wire, out);
}

fn bytes_field(num: u64, b: &[u8], out: &mut Vec<u8>) {
    field(num, 2, out);
    varint(b.len() as u64, out);
    out.extend_from_slice(b);
}

/// One `TensorProto` of float32 data.
fn tensor_proto(name: &str, shape: &[usize], data: &[f32]) -> Vec<u8> {
    let mut t = Vec::with_capacity(data.len() * 4 + 64);
    for d in shape {
        field(1, 0, &mut t); // dims
        varint(*d as u64, &mut t);
    }
    field(2, 0, &mut t); // data_type: FLOAT
    varint(1, &mut t);
    bytes_field(8, name.as_bytes(), &mut t);
    field(9, 2, &mut t); // raw_data
    varint((data.len() * 4) as u64, &mut t);
    for v in data {
        t.extend_from_slice(&v.to_le_bytes());
    }
    t
}

/// The complete `.onnx` bytes. A graph that needs no checkpoint is returned as it is.
pub fn with_weights(graph: &[u8], weights: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let model = Model::from_parts(graph, weights)?;
    let Some(map) = model.metadata.get("fsd.map") else {
        return Ok(graph.to_vec());
    };
    let mut inner = Vec::new();
    for line in map.lines().filter(|l| !l.trim().is_empty()) {
        let name = line.split('\t').next().unwrap_or("");
        let t = model
            .initializers
            .get(name)
            .ok_or_else(|| format!("the weight {name} is not there after linking"))?;
        bytes_field(5, &tensor_proto(name, &t.shape, t.f()?), &mut inner);
    }
    let mut out = Vec::with_capacity(graph.len() + inner.len() + 16);
    out.extend_from_slice(graph);
    bytes_field(7, &inner, &mut out);
    Ok(out)
}

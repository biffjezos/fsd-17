//! Turns a loaded model into a list of steps for one input size: everything that does not depend on the picture is computed once here
//! (casts of the weights, the arithmetic on shapes, `Shape`/`Gather`/`Concat` of sizes), so what is left is the network itself, with every
//! shape known. The same list runs on the CPU (`Plan::run`) and, in the perception crate, on the graphics card.
use crate::onnx::{Attr, Model, Node};
use crate::ops::{self, Bin, Op, Un};
use crate::tensor::{Data, Tensor};
use std::collections::HashMap;

/// Where a step's input comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Src {
    /// a stored tensor (a weight), index into `Plan::consts`
    Const(usize),
    /// the result of an earlier step (or the network input: value 0), index into the values
    Value(usize),
}

#[derive(Debug, Clone)]
pub struct Step {
    pub op: Op,
    pub inputs: Vec<Src>,
    /// the value this step makes
    pub out: usize,
    pub out_shape: Vec<usize>,
}

#[derive(Debug)]
pub struct Plan {
    pub consts: Vec<Tensor>,
    pub steps: Vec<Step>,
    /// shape of every value; value 0 is the network input
    pub value_shapes: Vec<Vec<usize>>,
    pub output: usize,
}

/// What the planner knows about a name.
#[derive(Clone)]
enum Slot {
    Const(usize),
    Value(usize),
}

struct Planner {
    consts: Vec<Tensor>,
    slots: HashMap<String, Slot>,
    steps: Vec<Step>,
    value_shapes: Vec<Vec<usize>>,
}

fn int_attr(n: &Node, k: &str, default: i64) -> i64 {
    match n.attrs.get(k) {
        Some(Attr::Int(v)) => *v,
        _ => default,
    }
}
fn ints_attr(n: &Node, k: &str) -> Option<Vec<i64>> {
    match n.attrs.get(k) {
        Some(Attr::Ints(v)) => Some(v.clone()),
        _ => None,
    }
}
fn float_attr(n: &Node, k: &str, default: f32) -> f32 {
    match n.attrs.get(k) {
        Some(Attr::Float(v)) => *v,
        _ => default,
    }
}

fn axis(a: i64, rank: usize) -> usize {
    if a < 0 {
        (a + rank as i64) as usize
    } else {
        a as usize
    }
}

impl Planner {
    fn tensor(&self, name: &str) -> Result<Option<&Tensor>, String> {
        Ok(match self.slots.get(name) {
            Some(Slot::Const(i)) => Some(&self.consts[*i]),
            _ => None,
        })
    }

    fn shape_of(&self, name: &str) -> Result<Vec<usize>, String> {
        match self.slots.get(name) {
            Some(Slot::Const(i)) => Ok(self.consts[*i].shape.clone()),
            Some(Slot::Value(v)) => Ok(self.value_shapes[*v].clone()),
            None => Err(format!("the name {name} is used before it is made")),
        }
    }

    fn const_ints(&self, name: &str, what: &str) -> Result<Vec<i64>, String> {
        let t = self
            .tensor(name)?
            .ok_or_else(|| format!("{what} must be known when the network is loaded"))?;
        Ok(t.i()?.to_vec())
    }

    /// The operator of a node, and which of its inputs are data (the others were parameters, now inside the operator).
    fn resolve(&self, n: &Node) -> Result<(Op, Vec<usize>), String> {
        let rank = |i: usize| self.shape_of(&n.inputs[i]).map(|s| s.len());
        let all = |k: usize| (0..k).collect::<Vec<usize>>();
        let present = |i: usize| n.inputs.get(i).is_some_and(|s| !s.is_empty());
        Ok(match n.op.as_str() {
            "Conv" => {
                let pads = ints_attr(n, "pads").unwrap_or(vec![0; 4]);
                let st = ints_attr(n, "strides").unwrap_or(vec![1, 1]);
                let dl = ints_attr(n, "dilations").unwrap_or(vec![1, 1]);
                (
                    Op::Conv {
                        group: int_attr(n, "group", 1) as usize,
                        stride: [st[0] as usize, st[1] as usize],
                        pad: [
                            pads[0] as usize,
                            pads[1] as usize,
                            pads[2] as usize,
                            pads[3] as usize,
                        ],
                        dil: [dl[0] as usize, dl[1] as usize],
                    },
                    all(n.inputs.len()),
                )
            }
            "ConvTranspose" => {
                let st = ints_attr(n, "strides").unwrap_or(vec![1, 1]);
                let pads = ints_attr(n, "pads").unwrap_or(vec![0; 4]);
                if pads.iter().any(|&p| p != 0) || int_attr(n, "group", 1) != 1 {
                    return Err("ConvTranspose with padding or groups is not supported".into());
                }
                (
                    Op::ConvTranspose {
                        stride: [st[0] as usize, st[1] as usize],
                    },
                    all(n.inputs.len()),
                )
            }
            "Gemm" => (
                Op::Gemm {
                    trans_a: int_attr(n, "transA", 0) == 1,
                    trans_b: int_attr(n, "transB", 0) == 1,
                    alpha: float_attr(n, "alpha", 1.0),
                    beta: float_attr(n, "beta", 1.0),
                },
                all(n.inputs.len()),
            ),
            "MatMul" => (Op::MatMul, vec![0, 1]),
            "Transpose" => {
                let r = rank(0)?;
                let perm = match ints_attr(n, "perm") {
                    Some(p) => p.iter().map(|&v| v as usize).collect(),
                    None => (0..r).rev().collect(),
                };
                (Op::Transpose { perm }, vec![0])
            }
            "Reshape" => {
                let src = self.shape_of(&n.inputs[0])?;
                let want = self.const_ints(&n.inputs[1], "the shape of a Reshape")?;
                let total: usize = src.iter().product();
                let mut shape: Vec<usize> = want
                    .iter()
                    .enumerate()
                    .map(|(i, &d)| {
                        if d == 0 && int_attr(n, "allowzero", 0) == 0 {
                            src[i]
                        } else if d < 0 {
                            0
                        } else {
                            d as usize
                        }
                    })
                    .collect();
                if let Some(at) = want.iter().position(|&d| d < 0) {
                    let known: usize = shape
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != at)
                        .map(|(_, &d)| d)
                        .product();
                    shape[at] = total / known.max(1);
                }
                (Op::Reshape { shape }, vec![0])
            }
            "Squeeze" => {
                let src = self.shape_of(&n.inputs[0])?;
                let axes: Vec<usize> = if present(1) {
                    self.const_ints(&n.inputs[1], "the axes of Squeeze")?
                        .iter()
                        .map(|&a| axis(a, src.len()))
                        .collect()
                } else {
                    src.iter()
                        .enumerate()
                        .filter(|(_, &d)| d == 1)
                        .map(|(i, _)| i)
                        .collect()
                };
                (
                    Op::Reshape {
                        shape: src
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| !axes.contains(i))
                            .map(|(_, &d)| d)
                            .collect(),
                    },
                    vec![0],
                )
            }
            "Unsqueeze" => {
                let src = self.shape_of(&n.inputs[0])?;
                let axes: Vec<i64> = match ints_attr(n, "axes") {
                    Some(a) => a,
                    None => self.const_ints(&n.inputs[1], "the axes of Unsqueeze")?,
                };
                let out_rank = src.len() + axes.len();
                let axes: Vec<usize> = axes.iter().map(|&a| axis(a, out_rank)).collect();
                let mut it = src.iter();
                let shape = (0..out_rank)
                    .map(|i| {
                        if axes.contains(&i) {
                            1
                        } else {
                            *it.next().unwrap_or(&1)
                        }
                    })
                    .collect();
                (Op::Reshape { shape }, vec![0])
            }
            "Concat" => (
                Op::Concat {
                    axis: axis(int_attr(n, "axis", 0), rank(0)?),
                },
                all(n.inputs.len()),
            ),
            "Add" => (Op::Binary(Bin::Add), vec![0, 1]),
            "Sub" => (Op::Binary(Bin::Sub), vec![0, 1]),
            "Mul" => (Op::Binary(Bin::Mul), vec![0, 1]),
            "Div" => (Op::Binary(Bin::Div), vec![0, 1]),
            "Pow" => (Op::Binary(Bin::Pow), vec![0, 1]),
            "Sqrt" => (Op::Unary(Un::Sqrt), vec![0]),
            "Erf" => (Op::Unary(Un::Erf), vec![0]),
            "Relu" => (Op::Unary(Un::Relu), vec![0]),
            "Sigmoid" => (Op::Unary(Un::Sigmoid), vec![0]),
            "Softmax" => (
                Op::Softmax {
                    axis: axis(int_attr(n, "axis", -1), rank(0)?),
                },
                vec![0],
            ),
            "LayerNormalization" => {
                if axis(int_attr(n, "axis", -1), rank(0)?) != rank(0)? - 1 {
                    return Err("LayerNormalization is supported over the last axis".into());
                }
                (
                    Op::LayerNorm {
                        eps: float_attr(n, "epsilon", 1e-5),
                    },
                    all(n.inputs.len().min(3)),
                )
            }
            "ReduceMean" => {
                let r = rank(0)?;
                let axes = ints_attr(n, "axes").ok_or("ReduceMean without axes")?;
                (
                    Op::ReduceMean {
                        axes: axes.iter().map(|&a| axis(a, r)).collect(),
                        keep: int_attr(n, "keepdims", 1) == 1,
                    },
                    vec![0],
                )
            }
            "Resize" => {
                let src = self.shape_of(&n.inputs[0])?;
                if !matches!(n.attrs.get("mode"), Some(Attr::Str(m)) if m == "linear") {
                    return Err("Resize is supported in linear mode".into());
                }
                let align = matches!(n.attrs.get("coordinate_transformation_mode"), Some(Attr::Str(m)) if m == "align_corners");
                let (h, w) = if present(3) {
                    let sz = self.const_ints(&n.inputs[3], "the size of a Resize")?;
                    (sz[2] as usize, sz[3] as usize)
                } else if present(2) {
                    let sc = self
                        .tensor(&n.inputs[2])?
                        .ok_or("the scales of a Resize must be known when the network is loaded")?
                        .f()?
                        .to_vec();
                    (
                        (src[2] as f32 * sc[2]).floor() as usize,
                        (src[3] as f32 * sc[3]).floor() as usize,
                    )
                } else {
                    return Err("Resize without sizes or scales".into());
                };
                (
                    Op::Resize {
                        h,
                        w,
                        align_corners: align,
                    },
                    vec![0],
                )
            }
            "Slice" => {
                let src = self.shape_of(&n.inputs[0])?;
                let starts = self.const_ints(&n.inputs[1], "the starts of Slice")?;
                let ends = self.const_ints(&n.inputs[2], "the ends of Slice")?;
                let axes: Vec<i64> = if present(3) {
                    self.const_ints(&n.inputs[3], "the axes of Slice")?
                } else {
                    (0..starts.len() as i64).collect()
                };
                let steps: Vec<i64> = if present(4) {
                    self.const_ints(&n.inputs[4], "the steps of Slice")?
                } else {
                    vec![1; starts.len()]
                };
                let mut ranges = vec![];
                for k in 0..starts.len() {
                    let a = axis(axes[k], src.len());
                    let dim = src[a] as i64;
                    let clamp = |v: i64| (if v < 0 { v + dim } else { v }).clamp(0, dim) as usize;
                    if steps[k] < 1 {
                        return Err("Slice with a negative step is not supported".into());
                    }
                    ranges.push((a, clamp(starts[k]), clamp(ends[k]), steps[k] as usize));
                }
                (Op::Slice { ranges }, vec![0])
            }
            "Gather" => {
                if int_attr(n, "axis", 0) != 0 {
                    return Err("Gather is supported along axis 0 of known integers".into());
                }
                (Op::Gather, vec![0, 1])
            }
            "Cast" => match int_attr(n, "to", 1) {
                1 | 10 => (
                    Op::Reshape {
                        shape: self.shape_of(&n.inputs[0])?,
                    },
                    vec![0],
                ),
                7 | 6 => (Op::CastInt, vec![0]),
                t => return Err(format!("Cast to type {t} is not supported")),
            },
            "Shape" => {
                let s = self.shape_of(&n.inputs[0])?;
                (
                    Op::Const(Tensor::int(
                        vec![s.len()],
                        s.iter().map(|&d| d as i64).collect(),
                    )),
                    vec![],
                )
            }
            "ConstantOfShape" => {
                let shape: Vec<usize> = self
                    .const_ints(&n.inputs[0], "the shape of ConstantOfShape")?
                    .iter()
                    .map(|&d| d as usize)
                    .collect();
                let len: usize = shape.iter().product();
                match n.attrs.get("value") {
                    Some(Attr::Tensor(t)) if !t.is_float() => {
                        let v = t.i()?.first().copied().unwrap_or(0);
                        (Op::Const(Tensor::int(shape, vec![v; len])), vec![])
                    }
                    Some(Attr::Tensor(t)) => {
                        let v = t.f()?.first().copied().unwrap_or(0.0);
                        (Op::Const(Tensor::float(shape, vec![v; len])), vec![])
                    }
                    _ => (Op::Const(Tensor::float(shape, vec![0.0; len])), vec![]),
                }
            }
            "Constant" => match n.attrs.get("value") {
                Some(Attr::Tensor(t)) => (Op::Const(t.clone()), vec![]),
                _ => return Err("a Constant that is not a tensor is not supported".into()),
            },
            other => return Err(format!("the operator {other} is not supported")),
        })
    }

    fn add(&mut self, n: &Node) -> Result<(), String> {
        let (op, data) = self
            .resolve(n)
            .map_err(|e| format!("{} {}: {e}", n.op, n.outputs.first().map_or("", |s| s)))?;
        let inputs: Vec<Slot> = data
            .iter()
            .map(|&i| {
                self.slots
                    .get(&n.inputs[i])
                    .cloned()
                    .ok_or_else(|| format!("{}: {} is not made yet", n.op, n.inputs[i]))
            })
            .collect::<Result<_, _>>()?;
        let out = &n.outputs[0];
        if inputs.iter().all(|s| matches!(s, Slot::Const(_))) {
            // known now: compute it now
            let ts: Vec<&Tensor> = inputs
                .iter()
                .map(|s| {
                    if let Slot::Const(i) = s {
                        &self.consts[*i]
                    } else {
                        unreachable!()
                    }
                })
                .collect();
            let r = ops::eval(&op, &ts).map_err(|e| format!("{} {out}: {e}", n.op))?;
            self.consts.push(r);
            self.slots
                .insert(out.clone(), Slot::Const(self.consts.len() - 1));
            return Ok(());
        }
        let shapes: Vec<Vec<usize>> = data
            .iter()
            .map(|&i| self.shape_of(&n.inputs[i]))
            .collect::<Result<_, _>>()?;
        let refs: Vec<&[usize]> = shapes.iter().map(|s| s.as_slice()).collect();
        let out_shape = ops::out_shape(&op, &refs).map_err(|e| format!("{} {out}: {e}", n.op))?;
        let id = self.value_shapes.len();
        self.value_shapes.push(out_shape.clone());
        self.steps.push(Step {
            op,
            inputs: inputs
                .iter()
                .map(|s| match s {
                    Slot::Const(i) => Src::Const(*i),
                    Slot::Value(v) => Src::Value(*v),
                })
                .collect(),
            out: id,
            out_shape,
        });
        self.slots.insert(out.clone(), Slot::Value(id));
        Ok(())
    }
}

impl Step {
    /// The operator's name (for messages).
    pub fn op_name(&self) -> String {
        let n = format!("{:?}", self.op);
        n.split(['{', '(']).next().unwrap_or("").trim().to_string()
    }
}

impl Plan {
    /// Plans a model for one input shape (the model must have a single input); the weights are copied.
    pub fn new(model: &Model, input_shape: &[usize]) -> Result<Self, String> {
        Self::build(model, model.initializers.clone(), input_shape)
    }

    /// The same, taking the weights out of the model (no second copy of them is made).
    pub fn from_model(mut model: Model, input_shape: &[usize]) -> Result<Self, String> {
        let inits = std::mem::take(&mut model.initializers);
        Self::build(&model, inits, input_shape)
    }

    fn build(
        model: &Model,
        initializers: std::collections::HashMap<String, Tensor>,
        input_shape: &[usize],
    ) -> Result<Self, String> {
        let [(input_name, _)] = model.inputs.as_slice() else {
            return Err(format!(
                "the model has {} inputs, one is expected",
                model.inputs.len()
            ));
        };
        let mut p = Planner {
            consts: vec![],
            slots: HashMap::new(),
            steps: vec![],
            value_shapes: vec![input_shape.to_vec()],
        };
        p.slots.insert(input_name.clone(), Slot::Value(0));
        let mut inits: Vec<(String, Tensor)> = initializers.into_iter().collect();
        inits.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, t) in inits {
            p.consts.push(t);
            p.slots.insert(name, Slot::Const(p.consts.len() - 1));
        }
        for n in &model.nodes {
            p.add(n)?;
        }
        let out = model.outputs.first().ok_or("the model has no output")?;
        let output = match p.slots.get(out) {
            Some(Slot::Value(v)) => *v,
            _ => return Err("the output does not depend on the input".into()),
        };
        let mut plan = Plan {
            consts: p.consts,
            steps: p.steps,
            value_shapes: p.value_shapes,
            output,
        };
        plan.drop_unused();
        Ok(plan)
    }

    /// Weights that no step uses (the originals of folded casts) are dropped, and the rest are renumbered.
    fn drop_unused(&mut self) {
        let mut used = vec![false; self.consts.len()];
        for s in &self.steps {
            for i in &s.inputs {
                if let Src::Const(c) = i {
                    used[*c] = true;
                }
            }
        }
        let mut map = vec![usize::MAX; self.consts.len()];
        let mut kept = vec![];
        for (i, t) in std::mem::take(&mut self.consts).into_iter().enumerate() {
            if used[i] {
                map[i] = kept.len();
                kept.push(t);
            }
        }
        self.consts = kept;
        for s in &mut self.steps {
            for i in &mut s.inputs {
                if let Src::Const(c) = i {
                    *c = map[*c];
                }
            }
        }
    }

    /// The network on the CPU. Returns the output tensor.
    pub fn run(&self, input: &[f32]) -> Result<Tensor, String> {
        self.run_timed(input, &|| 0.0, &mut |_, _| {})
    }

    /// Like `run`, and tells `report(step, seconds)` how long every step took by the given clock (seconds; the library has none of its
    /// own: a browser build has no `Instant`).
    pub fn run_timed(
        &self,
        input: &[f32],
        clock: &dyn Fn() -> f64,
        report: &mut dyn FnMut(&Step, f64),
    ) -> Result<Tensor, String> {
        let mut values: Vec<Option<Tensor>> = vec![None; self.value_shapes.len()];
        values[0] = Some(Tensor::float(self.value_shapes[0].clone(), input.to_vec()));
        // a value is dropped after its last reader, so the activations that are alive at once stay few
        let mut last = vec![0usize; values.len()];
        for (k, s) in self.steps.iter().enumerate() {
            for i in &s.inputs {
                if let Src::Value(v) = i {
                    last[*v] = k;
                }
            }
        }
        for (k, s) in self.steps.iter().enumerate() {
            let out = {
                let ins: Vec<&Tensor> = s
                    .inputs
                    .iter()
                    .map(|i| match i {
                        Src::Const(c) => Ok(&self.consts[*c]),
                        Src::Value(v) => values[*v]
                            .as_ref()
                            .ok_or_else(|| "a value was dropped before use".to_string()),
                    })
                    .collect::<Result<_, _>>()?;
                let t = clock();
                let out = ops::eval(&s.op, &ins)
                    .map_err(|e| format!("step {k} ({}): {e}", s.op_name()))?;
                report(s, clock() - t);
                out
            };
            values[s.out] = Some(out);
            for i in &s.inputs {
                if let Src::Value(v) = i {
                    if last[*v] == k && *v != self.output {
                        values[*v] = None;
                    }
                }
            }
        }
        values[self.output]
            .take()
            .ok_or_else(|| "no output".to_string())
    }

    /// Multiply-adds of every step.
    fn step_work(&self, s: &Step) -> f64 {
        let shapes: Vec<&[usize]> = s
            .inputs
            .iter()
            .map(|i| match i {
                Src::Const(c) => self.consts[*c].shape.as_slice(),
                Src::Value(v) => self.value_shapes[*v].as_slice(),
            })
            .collect();
        ops::cost(&s.op, &shapes, &s.out_shape)
    }

    /// Multiply-adds of the whole network (about).
    pub fn work(&self) -> f64 {
        self.steps.iter().map(|s| self.step_work(s)).sum()
    }

    /// Multiply-adds and count per operator name.
    pub fn work_by_op(&self) -> std::collections::BTreeMap<String, (usize, f64)> {
        let mut m = std::collections::BTreeMap::new();
        for s in &self.steps {
            let e = m.entry(s.op_name()).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += self.step_work(s);
        }
        m
    }
}

impl Data {
    pub fn kind(&self) -> &'static str {
        match self {
            Data::F(_) => "float",
            Data::I(_) => "integer",
        }
    }
}

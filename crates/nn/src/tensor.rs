//! The two kinds of value in a graph: float tensors (the network's data) and integer tensors (shapes and indices, always small).

#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    F(Vec<f32>),
    I(Vec<i64>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn float(shape: Vec<usize>, data: Vec<f32>) -> Self {
        debug_assert_eq!(shape.iter().product::<usize>(), data.len());
        Self {
            shape,
            data: Data::F(data),
        }
    }
    pub fn int(shape: Vec<usize>, data: Vec<i64>) -> Self {
        debug_assert_eq!(shape.iter().product::<usize>(), data.len());
        Self {
            shape,
            data: Data::I(data),
        }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn f(&self) -> Result<&[f32], String> {
        match &self.data {
            Data::F(v) => Ok(v),
            Data::I(_) => Err("a float tensor was expected".into()),
        }
    }
    /// The float values, moved out.
    pub fn into_floats(self) -> Result<Vec<f32>, String> {
        match self.data {
            Data::F(v) => Ok(v),
            Data::I(_) => Err("the tensor holds integers, floats were expected".into()),
        }
    }
    pub fn i(&self) -> Result<&[i64], String> {
        match &self.data {
            Data::I(v) => Ok(v),
            Data::F(_) => Err("an integer tensor was expected".into()),
        }
    }
    pub fn is_float(&self) -> bool {
        matches!(self.data, Data::F(_))
    }
    /// The same values under another shape.
    pub fn reshaped(&self, shape: Vec<usize>) -> Self {
        Self {
            shape,
            data: self.data.clone(),
        }
    }
}

/// Row-major strides of a shape.
pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// The shape two operands broadcast to (numpy rules), or an error.
pub fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    let n = a.len().max(b.len());
    (0..n)
        .map(|k| {
            let x = if k + a.len() >= n {
                a[k + a.len() - n]
            } else {
                1
            };
            let y = if k + b.len() >= n {
                b[k + b.len() - n]
            } else {
                1
            };
            match (x, y) {
                (x, y) if x == y => Ok(x),
                (1, y) => Ok(y),
                (x, 1) => Ok(x),
                _ => Err(format!("shapes {a:?} and {b:?} do not broadcast")),
            }
        })
        .collect()
}

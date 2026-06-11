//! The only file that touches `ort` APIs (rc-version churn isolation).

use std::path::Path;

use anyhow::{Context, Result};
use ndarray::Array2;
use ort::session::Session;
use ort::value::TensorRef;

pub struct Predictor {
    session: Session,
    input_name: String,
}

impl Predictor {
    pub fn load(root: &Path, name: &str, input_name: &str) -> Result<Self> {
        let path = root.join(format!("model/{name}.onnx"));
        let session = Session::builder()?
            .commit_from_file(&path)
            .with_context(|| format!("loading {}", path.display()))?;
        Ok(Self { session, input_name: input_name.to_string() })
    }

    /// Lower score = predicted better finish (model regresses finish position).
    pub fn predict(&mut self, x: Array2<f32>) -> Result<Vec<f32>> {
        let tensor = TensorRef::from_array_view(x.view())?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])?;
        let arr = outputs[0].try_extract_array::<f32>()?;
        Ok(arr.iter().copied().collect())
    }
}

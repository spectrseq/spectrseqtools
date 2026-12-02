use pyo3::prelude::*;
mod ukkonen;

/// A Python module implemented in Rust.
#[pymodule]
mod rust_core {
    use pyo3::prelude::*;

    #[pymodule_export]
    use super::ukkonen::find_matches;

    #[pyfunction]
    fn hello(name: &str) -> PyResult<String> {
        Ok(format!("Hello, {name}!"))
    }
}

use aag_rs::{GraphInput, Model, Statistics};
use anyhow::{ensure, Context, Result};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() == 3, "usage: aag-infer <checkpoint.pth|checkpoint.safetensors> <graph.json>");
    let model = if args[1].ends_with(".safetensors") {
        Model::load_safetensors(&args[1])?
    } else { Model::load_pth(&args[1])? };
    let graph: GraphInput = serde_json::from_str(&std::fs::read_to_string(&args[2])?).context("graph JSON")?;
    let result = model.predict(&graph,&Statistics::upstream()?)?;
    println!("{}",serde_json::to_string(&result)?);
    Ok(())
}

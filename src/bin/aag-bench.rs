use aag_rs::{GraphInput,Model,Statistics};
use anyhow::{ensure,Result};
use std::time::Instant;
fn main()->Result<()>{
    let a:Vec<_>=std::env::args().collect();ensure!(a.len()==3,"usage: aag-bench weights.pth faces");
    let n:usize=a[2].parse()?;ensure!((2..=4096).contains(&n),"supported range 2..4096");
    let model=Model::load_pth(&a[1])?;
    let mut src=Vec::new();let mut dst=Vec::new();
    // Synthetic bidirectional ring + chord, NOT a CAD accuracy fixture.
    for i in 0..n {for j in [(i+1)%n,(i+n-1)%n,(i+2)%n]{src.push(i);dst.push(j);}}
    let e=src.len();let g=GraphInput{face_ids:(0..n as u64).collect(),face_attr:vec![[0.1;10];n],edge_src:src,edge_dst:dst,edge_attr:vec![[0.2;12];e],face_grid:vec![vec![0.3;175];n]};
    let stats=Statistics::upstream()?;
    let t=Instant::now();let p=model.predict(&g,&stats)?;let ms=t.elapsed().as_secs_f64()*1000.;
    ensure!(p.instance_logits.len()==n,"output size");
    let peak_kib=std::fs::read_to_string("/proc/self/status").ok().and_then(|x|x.lines().find(|l|l.starts_with("VmHWM:")).and_then(|l|l.split_whitespace().nth(1)).and_then(|v|v.parse::<u64>().ok()));
    println!("{}",serde_json::json!({"synthetic":true,"faces":n,"directed_edges":e,"inference_ms":ms,"process_peak_rss_kib":peak_kib,"instance_output_f32_bytes":n*n*4}));
    Ok(())
}

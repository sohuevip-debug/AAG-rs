//! Full MFInstSeg class IDs, verified against dataset/Utils/parameters.py
//! and engine/inst_test_per_feature_metric.py at UPSTREAM_COMMIT.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use crate::Predictions;

pub const CLASS_NAMES: [&str;25] = [
    "chamfer","through_hole","triangular_passage","rectangular_passage","6sides_passage",
    "triangular_through_slot","rectangular_through_slot","circular_through_slot",
    "rectangular_through_step","2sides_through_step","slanted_through_step","Oring","blind_hole",
    "triangular_pocket","rectangular_pocket","6sides_pocket","circular_end_pocket",
    "rectangular_blind_slot","v_circular_end_blind_slot","h_circular_end_blind_slot",
    "triangular_blind_step","circular_blind_step","rectangular_blind_step","round","stock"
];
pub const STOCK: usize = 24;
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Feature {
    pub class_id: usize,
    pub face_ids: Vec<u64>,
    pub bottom_face_ids: Vec<u64>,
}
impl Feature {
    pub fn class_name(&self) -> &'static str { CLASS_NAMES[self.class_id] }
}
fn argmax(row: &[f32]) -> usize {
    let mut best=0;
    for i in 1..row.len() { if row[i]>row[best] { best=i; } }
    best
}
pub fn semantic_classes(p: &Predictions) -> Result<Vec<usize>> {
    validate(p)?;
    Ok(p.semantic_logits.iter().map(|r|argmax(r)).collect())
}
pub fn validate(p: &Predictions) -> Result<()> {
    let n=p.face_ids.len();
    ensure!(n>0 && p.face_ids.iter().copied().collect::<HashSet<_>>().len()==n, "invalid face IDs");
    ensure!(p.semantic_logits.len()==n && p.semantic_logits.iter().all(|r|r.len()==25), "semantic dimensions");
    ensure!(p.instance_logits.len()==n && p.instance_logits.iter().all(|r|r.len()==n), "instance dimensions");
    ensure!(p.bottom_logits.len()==n && p.bottom_logits.iter().all(|r|r.len()==1), "bottom dimensions");
    ensure!(p.semantic_logits.iter().flatten().chain(p.instance_logits.iter().flatten()).chain(p.bottom_logits.iter().flatten()).all(|x|x.is_finite()), "nonfinite logits");
    Ok(())
}
/// Upstream greedy directed row assignment; not connected components or symmetric closure.
/// Keep stock proposals consumed as upstream does. Bottoms are an additional output
/// (upstream feature-level script disables its bottom processing).
pub fn extract(p: &Predictions) -> Result<Vec<Feature>> {
    validate(p)?;
    let n=p.face_ids.len();
    let mut used=vec![false;n];
    let mut out=Vec::new();
    for i in 0..n {
        if used[i] {continue;}
        let mut rows=Vec::new();
        for j in 0..n {
            // Equivalent to FP32 sigmoid > .5 except extremely near zero, where
            // sigmoid can round to .5; compute sigmoid explicitly for parity.
            if !used[j] && sigmoid_positive(p.instance_logits[i][j]) {
                used[j]=true; rows.push(j);
            }
        }
        if rows.is_empty() {continue;}
        let mut sums=[0f32;25];
        for &j in &rows { for (sum,&v) in sums.iter_mut().zip(&p.semantic_logits[j]) { *sum+=v; } }
        let class_id=argmax(&sums);
        if class_id==STOCK {continue;}
        let mut face_ids:Vec<_>=rows.iter().map(|&j|p.face_ids[j]).collect();
        let mut bottom_face_ids:Vec<_>=rows.iter().filter(|&&j|sigmoid_positive(p.bottom_logits[j][0])).map(|&j|p.face_ids[j]).collect();
        face_ids.sort_unstable(); bottom_face_ids.sort_unstable();
        out.push(Feature{class_id,face_ids,bottom_face_ids});
    }
    Ok(out)
}
pub fn sigmoid_positive(logit: f32) -> bool { (1.0f32/(1.0+(-logit).exp()))>0.5 }

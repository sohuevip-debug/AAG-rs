use aag_rs::{GraphInput, Model, Statistics};
#[test]
#[ignore = "requires pinned upstream checkpoint; CI explicitly runs this test"]
fn original_checkpoint_forward() {
    let path=std::env::var("AAGNET_CHECKPOINT").expect("AAGNET_CHECKPOINT required");
    let m=Model::load_pth(path).unwrap();
    assert!(m.tensor_count()>50);
    let g=GraphInput { face_ids:vec![91,4,29],face_attr: vec![[0.1;10];3],
        edge_src:vec![0,1,1,2],edge_dst:vec![1,0,2,1],
        edge_attr:vec![[0.2;12];4],face_grid:vec![vec![0.3;175];3] };
    let p=m.predict(&g,&Statistics::upstream().unwrap()).unwrap();
    assert_eq!(p.face_ids,g.face_ids);
    assert_eq!(p.semantic_logits.len(),3); assert!(p.semantic_logits.iter().all(|x| x.len()==25));
    assert_eq!(p.instance_logits.len(),3); assert!(p.instance_logits.iter().all(|x| x.len()==3));
    assert_eq!(p.bottom_logits.len(),3); assert!(p.bottom_logits.iter().all(|x| x.len()==1));
    assert!(p.semantic_logits[0].iter().any(|x| x.abs()>1e-5));
}

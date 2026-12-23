//! Streaming upstream graphs.json reader: one graph in memory at a time.
use anyhow::{ensure, Context, Result};
use serde::{de::{self, SeqAccess, Visitor}, Deserialize, Deserializer};
use serde_json::Value;
use std::{collections::{BTreeMap,HashSet},fmt,io::Read};
use crate::{GraphInput,features::{Feature,STOCK}};

#[derive(Debug, Deserialize)]
struct RawLabels { seg:BTreeMap<String,usize>, inst:Vec<Vec<u8>>, bottom:BTreeMap<String,u8> }
#[derive(Debug, Clone)]
pub struct Labels { pub semantic:Vec<usize>, pub instance:Vec<Vec<u8>>, pub bottom:Vec<u8>, pub features:Vec<Feature> }
impl Labels {
    pub fn parse(json:&str, name:&str, ids:&[u64])->Result<Self> {
        let mut entries:Vec<(String,RawLabels)>=serde_json::from_str(json)?;
        ensure!(entries.len()==1 && entries[0].0==name,"label sample ID mismatch");
        let (_,raw)=entries.pop().unwrap();
        let n=ids.len();
        ensure!(n>0 && raw.seg.len()==n && raw.bottom.len()==n && raw.inst.len()==n,"label dimensions");
        ensure!(raw.inst.iter().all(|r|r.len()==n && r.iter().all(|&x|x<=1)),"invalid instance matrix");
        let semantic=(0..n).map(|i|raw.seg.get(&i.to_string()).copied().context("missing semantic face row")).collect::<Result<Vec<_>>>()?;
        let bottom=(0..n).map(|i|raw.bottom.get(&i.to_string()).copied().context("missing bottom face row")).collect::<Result<Vec<_>>>()?;
        ensure!(semantic.iter().all(|&x|x<=STOCK) && bottom.iter().all(|&x|x<=1),"invalid label range");
        let mut used=vec![false;n]; let mut features=Vec::new();
        for i in 0..n {
            let rows:Vec<_>=(0..n).filter(|&j|raw.inst[i][j]==1).collect();
            if semantic[i]==STOCK {
                ensure!(rows.is_empty(),"stock face has instance"); continue;
            }
            ensure!(raw.inst[i][i]==1,"missing instance diagonal");
            if used[i] {continue;}
            for &j in &rows {
                ensure!(!used[j] && semantic[j]==semantic[i] && raw.inst[j]==raw.inst[i],"non-clique or inconsistent instance");
                used[j]=true;
            }
            let mut face_ids:Vec<_>=rows.iter().map(|&j|ids[j]).collect();
            let mut bottom_face_ids:Vec<_>=rows.iter().filter(|&&j|bottom[j]==1).map(|&j|ids[j]).collect();
            face_ids.sort_unstable(); bottom_face_ids.sort_unstable();
            features.push(Feature{class_id:semantic[i],face_ids,bottom_face_ids});
        }
        Ok(Self{semantic,instance:raw.inst,bottom,features})
    }
}
pub fn partition(text:&str)->Result<Vec<String>> {
    let names:Vec<_>=text.lines().map(str::trim).filter(|s|!s.is_empty()).map(str::to_owned).collect();
    ensure!(!names.is_empty(),"empty partition");
    ensure!(names.iter().all(|s|s.chars().all(|c|c.is_ascii_alphanumeric()||c=='_'||c=='-')),"invalid partition ID");
    ensure!(names.iter().collect::<HashSet<_>>().len()==names.len(),"duplicate partition ID");
    Ok(names)
}
/// Dataset-local row IDs, *not* persistent CAD TopologyIds.
pub fn graph_from_value(value:Value)->Result<GraphInput> {
    let n=value["graph"]["num_nodes"].as_u64().context("missing num_nodes")?;
    ensure!(n<=4096,"face count exceeds inference limit");
    GraphInput::from_upstream_json(&serde_json::to_string(&value)?,(0..n).collect())
}
pub fn visit_graphs<R:Read,F:FnMut(String,Value)->Result<()>>(reader:R, mut callback:F)->Result<()> {
    struct Rows<'a,F>(&'a mut F);
    impl<'de,F:FnMut(String,Value)->Result<()>> Visitor<'de> for Rows<'_,F> {
        type Value=();
        fn expecting(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{ write!(f,"array of [sample ID, graph]") }
        fn visit_seq<A:SeqAccess<'de>>(self,mut seq:A)->std::result::Result<(),A::Error>{
            while let Some((name,value))=seq.next_element::<(String,Value)>()? {
                (self.0)(name,value).map_err(de::Error::custom)?;
            }
            Ok(())
        }
    }
    let mut d=serde_json::Deserializer::from_reader(reader);
    d.deserialize_seq(Rows(&mut callback))?; d.end()?; Ok(())
}

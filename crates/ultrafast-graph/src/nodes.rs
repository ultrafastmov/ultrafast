//! The nodes of a graph.

use crate::{Node, NodeId};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, btree_map};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// Nodes by id. Copies share them until one is changed: a film is laid out in
/// a dozen steps, each a document of its own that has most of its graphs from
/// the one before.
#[derive(Clone, PartialEq, Default)]
pub struct Nodes(Arc<BTreeMap<NodeId, Node>>);

impl Nodes {
    pub fn new() -> Nodes {
        Nodes::default()
    }

    /// Whether they are the very same nodes, not just equal ones.
    pub fn same(&self, o: &Nodes) -> bool {
        Arc::ptr_eq(&self.0, &o.0)
    }

    /// The map itself (a copy, while others have it too).
    pub fn into_map(self) -> BTreeMap<NodeId, Node> {
        Arc::unwrap_or_clone(self.0)
    }
}

impl std::fmt::Debug for Nodes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl Deref for Nodes {
    type Target = BTreeMap<NodeId, Node>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// (Nodes that others have too are copied first: look before reaching for
/// what isn't there.)
impl DerefMut for Nodes {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.0)
    }
}

impl From<BTreeMap<NodeId, Node>> for Nodes {
    fn from(nodes: BTreeMap<NodeId, Node>) -> Nodes {
        Nodes(Arc::new(nodes))
    }
}

impl<const N: usize> From<[(NodeId, Node); N]> for Nodes {
    fn from(nodes: [(NodeId, Node); N]) -> Nodes {
        BTreeMap::from(nodes).into()
    }
}

impl FromIterator<(NodeId, Node)> for Nodes {
    fn from_iter<I: IntoIterator<Item = (NodeId, Node)>>(nodes: I) -> Nodes {
        nodes.into_iter().collect::<BTreeMap<_, _>>().into()
    }
}

impl Extend<(NodeId, Node)> for Nodes {
    fn extend<I: IntoIterator<Item = (NodeId, Node)>>(&mut self, nodes: I) {
        (**self).extend(nodes)
    }
}

impl IntoIterator for Nodes {
    type Item = (NodeId, Node);
    type IntoIter = btree_map::IntoIter<NodeId, Node>;

    fn into_iter(self) -> Self::IntoIter {
        self.into_map().into_iter()
    }
}

impl<'a> IntoIterator for &'a Nodes {
    type Item = (&'a NodeId, &'a Node);
    type IntoIter = btree_map::Iter<'a, NodeId, Node>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a> IntoIterator for &'a mut Nodes {
    type Item = (&'a NodeId, &'a mut Node);
    type IntoIter = btree_map::IterMut<'a, NodeId, Node>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl Serialize for Nodes {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Nodes {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Nodes, D::Error> {
        BTreeMap::deserialize(d).map(Nodes::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_share_nodes_until_one_changes() {
        let node = |op: &str| Node {
            op: op.into(),
            ..Default::default()
        };
        let a: Nodes = [("x".to_string(), node("solid"))].into();
        let mut b = a.clone();
        assert!(a.same(&b));
        // (Looking changes nothing.)
        assert_eq!(b["x"].op, "solid");
        assert!(a.same(&b));
        b.get_mut("x").unwrap().op = "shape".into();
        assert!(!a.same(&b) && a != b);
        assert_eq!((a["x"].op.as_str(), b["x"].op.as_str()), ("solid", "shape"));
        // The one that has them to itself changes them in place.
        let at = std::ptr::from_ref(&*b);
        b.insert("y".into(), node("over"));
        assert_eq!(std::ptr::from_ref(&*b), at);
        // They are written as the map they are.
        let written = serde_json::to_string(&b).unwrap();
        assert_eq!(written, serde_json::to_string(&*b).unwrap());
        assert_eq!(serde_json::from_str::<Nodes>(&written).unwrap(), b);
    }
}

//! Items: an ordered list a node holds (the shots of a sequence, the layers
//! of a scene, the bones of a rig, the boxes of a mesh).

use crate::{Edit, EditError, NodeId, Param};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One entry of a node's `items`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Item {
    /// Its name within the node (`node#id` in messages and edits).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// The node it shows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<NodeId>,
    /// Another node it uses (what covers a cut).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<NodeId>,
    /// Sounds that go with it (`audio` nodes).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sounds: Vec<NodeId>,
    /// Its params: everything else written on it.
    #[serde(flatten)]
    pub params: BTreeMap<String, Param>,
}

impl Item {
    /// The nodes it names, with the key each is under.
    pub fn sources(&self) -> impl Iterator<Item = (&'static str, &NodeId)> {
        (self.source.iter().map(|s| ("source", s)))
            .chain(self.with.iter().map(|s| ("with", s)))
            .chain(self.sounds.iter().map(|s| ("sounds", s)))
    }

    pub(crate) fn sources_mut(&mut self) -> impl Iterator<Item = &mut NodeId> {
        self.source.iter_mut().chain(&mut self.with).chain(&mut self.sounds)
    }

    /// How messages name it: its id, else its place (from 0).
    pub fn name(&self, place: usize) -> String {
        self.id.clone().unwrap_or_else(|| place.to_string())
    }
}

/// `names`, so that no two are the same: one an earlier one has gets a number
/// after it (`door~2`). Nodes made for items are called by these, under the
/// node that has them, and nodes made for that node itself by names that begin
/// with `__`, which no item's does (`~__x`).
pub fn names_apart<S: Into<String>>(names: impl IntoIterator<Item = S>) -> Vec<String> {
    let mut taken = BTreeSet::new();
    let each = names.into_iter().map(|name| {
        let mut name: String = name.into();
        if name.starts_with("__") {
            name.insert(0, '~');
        }
        let mut it = name.clone();
        let mut k = 2;
        while !taken.insert(it.clone()) {
            it = format!("{name}~{k}");
            k += 1;
        }
        it
    });
    each.collect()
}

/// Which item an edit means: its id, or its place (from 0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ItemRef {
    Place(usize),
    Id(String),
}

impl std::fmt::Display for ItemRef {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            ItemRef::Place(n) => write!(f, "{n}"),
            ItemRef::Id(s) => f.write_str(s),
        }
    }
}

impl ItemRef {
    fn find(&self, items: &[Item]) -> Option<usize> {
        match self {
            ItemRef::Place(n) => (*n < items.len()).then_some(*n),
            ItemRef::Id(s) => items.iter().position(|i| i.id.as_ref() == Some(s)),
        }
    }
}

/// Applies an edit of a node's items. Whether they changed.
pub(crate) fn apply(node: &str, items: &mut Vec<Item>, e: &Edit) -> Result<bool, EditError> {
    let missing = |item: &ItemRef| EditError::NoSuchItem(node.to_string(), item.to_string());
    let before = items.clone();
    match e {
        Edit::SetItems { items: new, .. } => *items = new.clone(),
        Edit::AddItem { item, at, .. } => {
            let at = at.unwrap_or(items.len()).min(items.len());
            items.insert(at, item.clone());
        }
        Edit::SetItem { item, set, .. } => {
            let i = item.find(items).ok_or_else(|| missing(item))?;
            // What is given replaces what was there; null takes it away.
            let mut v = serde_json::to_value(&items[i]).unwrap_or_default();
            if let Some(o) = v.as_object_mut() {
                for (k, x) in set {
                    match x {
                        serde_json::Value::Null => o.remove(k),
                        x => o.insert(k.clone(), x.clone()),
                    };
                }
            }
            items[i] = serde_json::from_value(v)
                .map_err(|e| EditError::BadItem(node.to_string(), item.to_string(), e.to_string()))?;
        }
        Edit::RemoveItem { item, .. } => {
            let i = item.find(items).ok_or_else(|| missing(item))?;
            items.remove(i);
        }
        Edit::MoveItem { item, to, .. } => {
            let i = item.find(items).ok_or_else(|| missing(item))?;
            let moved = items.remove(i);
            items.insert((*to).min(items.len()), moved);
        }
        _ => {}
    }
    Ok(*items != before)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_two_names_are_the_same() {
        assert_eq!(
            names_apart(["door", "door", "1", "door~2", "door", "__cut"]),
            ["door", "door~2", "1", "door~2~2", "door~3", "~__cut"]
        );
    }
}
